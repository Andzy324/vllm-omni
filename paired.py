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
import statistics as st

names = ["trtllm", "triton"]


def bench(seed, n, k):
    key = f"s{seed}-b{n}-k{k}"
    fixtures = [(l, inputs(i, n, k)) for i, l in layers.items()]
    before = [[v.clone() for v in t] for l, t in fixtures]

    def forward(backend):
        return [apply(backend, l, t) for l, t in fixtures]

    for _ in range(4):
        for name in names:
            forward(name)
    torch.cuda.synchronize()

    def measure(fns):
        samples = {name: [] for name in names}
        begin, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        begin.record()
        end.record()
        end.synchronize()
        for j in range(24):
            for name in names[:: 1 if j % 2 == 0 else -1]:
                begin.record()
                value = fns[name]()
                end.record()
                end.synchronize()
                if j >= 4:
                    samples[name].append(begin.elapsed_time(end) * 1000 / 40)
                del value
        return samples

    times = {
        "eager": measure({name: lambda name=name: forward(name) for name in names})
    }
    result = {name: torch.stack(forward(name)) for name in names}
    assert all(v.shape == (40, n, 2048) and v.isfinite().all() for v in result.values())
    torch.cuda.synchronize()
    graphs = {}
    snapshots = {}
    for name in names:
        graphs[name] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[name]):
            snapshots[name] = forward(name)
    times["graph"] = measure({name: g.replay for name, g in graphs.items()})
    torch.cuda.synchronize()
    graph_diff = {
        name: float(
            (torch.stack(snapshots[name]).float() - result[name].float()).abs().max()
        )
        for name in names
    }
    assert all(
        torch.equal(u, v)
        for (_, t), row in zip(fixtures, before)
        for u, v in zip(t, row)
    )
    base = result["trtllm"].float()
    diff = result["triton"].float() - base
    rel = diff.flatten(1).norm(dim=1) / base.flatten(1).norm(dim=1)
    assert rel.isfinite().all()
    torch.save(
        dict(
            **{name: v.cpu() for name, v in result.items()},
            fixtures=[tuple(v.cpu() for v in t) for l, t in fixtures],
        ),
        out / (key + ".pt"),
    )
    stats = dict(
        seed=seed,
        b=n,
        shared=k,
        times=times,
        graph_max_abs=graph_diff,
        relative_l2=rel.tolist(),
        max_abs=diff.abs().flatten(1).amax(dim=1).tolist(),
    )
    (out / (key + ".json")).write_text(json.dumps(stats))
    print(
        key,
        {
            m: [round(st.median(group[name]), 2) for name in names]
            for m, group in times.items()
        },
        graph_diff,
        rel.max().item(),
    )


for seed in [137, 941]:
    for n in (2, 1, 4, 8):
        for k in [0] if n == 1 else [0, 4, 8]:
            bench(seed, n, k)
