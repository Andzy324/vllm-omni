import json, csv, sys, statistics as st
from pathlib import Path

src = Path(sys.argv[1])


def read(p):
    return json.loads((src / p).read_text())


def kernels(p):
    events = read(p)["traceEvents"]
    assert not any(e.get("name") == "cudaGraphLaunch" for e in events)
    s = sorted(
        [
            e
            for e in events
            if e.get("cat") == "kernel"
            and any(
                t in e["name"]
                for t in [
                    "routingIndicesBlockKernel",
                    "bmm_Bf16",
                    "finalizeKernelSmallBatch",
                ]
            )
        ],
        key=lambda x: x["ts"],
    )
    assert len(s) % 160 == 0, len(s)
    for i in range(0, len(s), 4):
        a, b, c, d = s[i : i + 4]
        assert (
            "routingIndicesBlockKernel" in a["name"]
            and "swiGlu" in b["name"]
            and c["name"].startswith("bmm_Bf16")
            and "finalizeKernelSmallBatch" in d["name"]
        )
        yield b["dur"] + c["dur"]


def summary(x):
    return [round(n, 3) for n in (min(x), st.median(x), max(x))]


if (src / "control.json").exists():
    arr = list(kernels("control.json"))
    orders = sum(read("orders.json"), [])
    assert len(arr) == 40 * len(orders) == 720
    rows = [(k, sum(arr[i * 40 : i * 40 + 40]) / 2) for i, k in enumerate(orders)]
    with (src / "control.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["shared", "experts_us_per_token"])
        w.writerows(rows)
    for k in (0, 4, 8):
        print("control", k, summary([v for n, v in rows if n == k]))
out = []
for file in sorted(src.glob("*.overlap")):
    key = file.stem
    a = read(file.name)
    v = list(kernels(key + ".json"))
    assert len(a) == len(v) == 40
    out.append([key, st.mean(a), sum(v) / 2])
if out:
    print(
        "serving", len(out), summary([x[1] for x in out]), summary([x[2] for x in out])
    )
    if len(out) > 2 and len(set(v[1] for v in out)) > 1:
        print("r", st.correlation(*list(zip(*out))[1:]))
    with (src / "serving.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["sample", "mean_shared", "experts_us_per_token"])
        w.writerows(out)
