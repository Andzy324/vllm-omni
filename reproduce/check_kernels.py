"""Check kernel schedules on the pinned B200 build from private Kineto files."""

import json, sys
from pathlib import Path
from collections import Counter

counts = Counter()
for arg in sys.argv[1:]:
    root = Path(arg)
    for path in sorted(root.glob("*.json")):
        if "step" not in path.name and path.name != "control.json":
            continue
        control = path.name == "control.json"
        b = 2 if control else int(path.stem.split("step")[0].strip("-").split("b")[-1])
        a = json.loads(path.read_text())["traceEvents"]
        k = [x["name"] for x in a if x.get("cat") == "kernel"]
        dims = 720 if control else 40
        assert (
            sum(
                "routingIndicesBlockKernel" in n or "routingIndicesDynBlockKernel" in n
                for n in k
            )
            == dims
        )
        assert sum("routingIndicesDynBlockKernel" in n for n in k) == (
            dims if b == 8 else 0
        )
        assert sum("finalizeKernelSmallBatch" in n for n in k) == dims
        for first in (True, False):
            names = [
                n for n in k if n.startswith("bmm_Bf16") and ("swiGlu" in n) == first
            ]
            assert len(names) == dims
            sched = "schedS" if b == 1 or (b == 2 and first) else "schPd2x1x2x3"
            assert all(sched in n and "t128x8x128" in n for n in names), (
                path.name,
                first,
            )
        counts[("control" if control else "serving", b)] += 1
print(counts)
