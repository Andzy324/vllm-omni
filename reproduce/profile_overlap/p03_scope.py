import os, json, time
from pathlib import Path
from collections import Counter
import torch

folder = Path(os.environ["OUT"])
counts = Counter()
records = (folder / "steps.jsonl").open("a", buffering=1)


def start(batch, desc, q, u, assisted):
    b = int(batch.num_reqs)
    n = int(batch.num_tokens)
    meta = dict(
        batch=b,
        tokens=n,
        padded=int(batch.num_tokens_after_padding),
        prefill=bool(batch.has_prefill),
        mode=str(desc.cg_mode),
        query=q,
        uniform=u,
        assisted=bool(assisted),
    )
    eligible = (
        not meta["prefill"]
        and b == n == meta["padded"]
        and q == 1
        and b in (1, 2, 4, 8)
    )
    marker = folder / "target"
    label = marker.read_text().strip() if marker.exists() else ""
    eligible = eligible and label.endswith(f"-b{b}")
    meta["group"] = label
    if eligible:
        counts[label] += 1
    key = (
        f"{label}-step{counts[label]}"
        if eligible and counts[label] in (3, 6, 9)
        else None
    )
    print(json.dumps(dict(**meta, trace=key), default=str), file=records)
    if not key:
        return
    torch.cuda.synchronize()
    ctx = torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=True,
        with_stack=False,
    )
    install(key)
    ctx.start()
    return ctx, key


def finish(state):
    if state is None:
        return
    ctx, key = state
    torch.cuda.synchronize()
    ctx.stop()
    ctx.export_chrome_trace(str(folder / (key + ".json")))
    collect(key)


def install(key):
    global original, ids, calls
    import flashinfer

    original = flashinfer.fused_moe.trtllm_bf16_moe
    ids = torch.full((40, 2, 8), -1, dtype=torch.int16, device="cuda")
    calls = []

    def record(*args, **kw):
        idx = len(calls)
        if args or idx >= 40 or kw["routing_logits"].shape != (2, 256):
            return original(*args, **kw)
        snap = kw.copy()
        if key == "r1-b2-step9":
            snap["hidden_states"] = kw["hidden_states"].clone()
        calls.append(snap)
        kw["routing_replay_out"] = ids[idx]
        return original(**kw)

    flashinfer.fused_moe.trtllm_bf16_moe = record


def overlap(rows):
    assert len(rows) == 40
    result = []
    for a, b in rows:
        assert len(set(a)) == len(set(b)) == 8 and min(a + b) >= 0 and max(a + b) < 256
        result.append(len(set(a) & set(b)))
    return result


def collect(key):
    import flashinfer, traceback

    flashinfer.fused_moe.trtllm_bf16_moe = original
    try:
        assert len(calls) == 40, len(calls)
        (folder / (key + ".overlap")).write_text(json.dumps(overlap(ids.tolist())))
        if key == "r1-b2-step9":
            control()
    except Exception:
        with (folder / "capture_errors.log").open("a") as f:
            traceback.print_exc(file=f)
    finally:
        calls.clear()


def control():
    import random, itertools

    rng = random.Random(137)
    cases = {}
    for shared in (0, 4, 8):
        cases[shared] = []
    for layer, kw in enumerate(calls):
        assert kw["routing_bias"] is None
        pool = rng.sample(range(256), 16)
        for shared, case in cases.items():
            logits = torch.full_like(kw["routing_logits"], -12.0)
            for row, indices in enumerate(
                (pool[:8], pool[:shared] + pool[8 : 16 - shared])
            ):
                logits[row, indices] = torch.arange(
                    8, 0, -1, dtype=logits.dtype, device="cuda"
                )
            case.append(dict(kw, routing_logits=logits, routing_replay_out=ids[layer]))

    def one(case):
        for kwargs in cases[case]:
            original(**kwargs)

    for k in cases:
        one(k)
        assert overlap(ids.tolist()) == [k] * 40
    orders = list(itertools.permutations(cases))
    rng.shuffle(orders)
    (folder / "orders.json").write_text(json.dumps(orders))
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as p:
        for order in orders:
            for k in order:
                one(k)
        torch.cuda.synchronize()
    p.export_chrome_trace(str(folder / "control.json"))
