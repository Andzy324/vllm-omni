import os, json, sys, random
from pathlib import Path
import torch
from safetensors import safe_open
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    convert_moe_weights_to_flashinfer_trtllm_block_layout as convert,
)
from vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe import (
    view_as_block_major_k,
)
from flashinfer.fused_moe import trtllm_bf16_routed_moe

out = Path(sys.argv[1])
model = Path(os.environ["MODEL_PATH"])
index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
seed = int(os.getenv("P04_SEED", "137"))
torch.manual_seed(seed)
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
print(torch.cuda.get_device_name(), torch.__version__)


def load(i, name):
    key = f"llm.model.layers.{i}.mlp.experts.{name}"
    with safe_open(str(model / index[key]), framework="pt", device="cpu") as src:
        return src.get_tensor(key).cuda()


def layer(i):
    a = load(i, "gate_up_proj")
    b = load(i, "down_proj")
    u, v = a.clone(), b.clone()
    convert({}, u, v)
    return a, b, view_as_block_major_k(u), view_as_block_major_k(v)


def inputs(i, n, k):
    pool = random.Random(seed + i).sample(range(256), 8 * n)
    ids = [pool[:8]] + [pool[:k] + pool[j * 8 : j * 8 + 8 - k] for j in range(1, n)]
    gen = torch.Generator().manual_seed(seed + i + n * 100)
    x = torch.randn(n, 2048, generator=gen).bfloat16().cuda()
    w = torch.randn(n, 8, generator=gen).softmax(-1).bfloat16().float().cuda()
    return x, torch.tensor(ids, dtype=torch.int32, device="cuda"), w


def apply(name, l, t):
    a, b, u, v = l
    x, idx, w = t
    if name == "triton":
        return fused_experts(x, a, b, w.float(), idx, global_num_experts=256)
    r = trtllm_bf16_routed_moe(
        (idx, w), x, u, v, 256, 8, None, None, 512, 0, 256, routing_method_type=1
    )
    return r[0] if isinstance(r, (list, tuple)) else r


def ref(l, t):
    a, b = l[:2]
    x, idx, w = t
    g, h = torch.einsum("ntij,nj->nti", a[idx].float(), x.float()).chunk(2, -1)
    y = torch.einsum("ntij,ntj->nti", b[idx].float(), torch.nn.functional.silu(g) * h)
    return (y * w.float().unsqueeze(-1)).sum(1)


def check(l, t):
    z = ref(l, t)
    metrics = {}
    for name in ["trtllm", "triton"]:
        y = apply(name, l, t).float()
        assert y.shape == z.shape and y.isfinite().all()
        metrics[name] = float((y - z).norm() / z.norm())
    return metrics


layers = {i: layer(i) for i in range(40)}
print("layers ready", torch.cuda.memory_allocated())
for n in (1, 2, 4, 8):
    for k in [0] if n == 1 else [0, 4, 8]:
        fixtures = [(l, inputs(i, n, k)) for i, l in layers.items()]
        before = [[v.clone() for v in t] for l, t in fixtures]
        errors = [check(*p) for p in fixtures]
        assert max(max(m.values()) for m in errors) < 0.02

        def forward(backend):
            for l, t in fixtures:
                apply(backend, l, t)

        names = ["trtllm", "triton"]
        for _ in range(3):
            for name in names:
                forward(name)
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            for j in range(6):
                for name in names[:: 1 if j % 2 == 0 else -1]:
                    with torch.profiler.record_function("case_" + name):
                        forward(name)
            torch.cuda.synchronize()
        assert all(
            torch.equal(u, v)
            for (_, t), row in zip(fixtures, before)
            for u, v in zip(t, row)
        )
        key = f"b{n}-k{k}"
        prof.export_chrome_trace(str(out / (key + ".json")))
        (out / (key + ".errors")).write_text(json.dumps(errors))
        print(key, errors[0])
