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
    ctx.start()
    return ctx, key


def finish(state):
    if state is None:
        return
    ctx, key = state
    torch.cuda.synchronize()
    ctx.stop()
    ctx.export_chrome_trace(str(folder / (key + ".json")))
