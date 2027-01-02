import csv, json
from pathlib import Path

src = Path("paired")
out = Path(".")
data = [json.loads(f.read_text()) for f in sorted(src.glob("s*.json"))]
assert len(data) == 20
with (
    (out / "paired" / "samples.csv").open("w") as f,
    (out / "paired" / "errors.csv").open("w") as g,
):
    w, v = csv.writer(f), csv.writer(g)
    w.writerow(
        [
            "seed",
            "B",
            "shared",
            "dispatch",
            "pair",
            "TRTLLM_us_per_layer",
            "Triton_us_per_layer",
        ]
    )
    v.writerow(["seed", "B", "shared", "layer", "relative_L2", "max_abs"])
    for d in data:
        key = [int(d[k]) for k in ("seed", "b", "shared")]
        assert all(x == 0 for x in d["graph_max_abs"].values())
        for mode in ("eager", "graph"):
            ts = d["times"][mode]
            assert len(ts["trtllm"]) == len(ts["triton"]) == 20
            for i, (x, y) in enumerate(zip(ts["trtllm"], ts["triton"])):
                assert 0 < x < 10000 and 0 < y < 10000
                w.writerow(key + [mode, i + 1, x, y])
        assert len(d["relative_l2"]) == len(d["max_abs"]) == 40
        for i, (x, y) in enumerate(zip(d["relative_l2"], d["max_abs"])):
            assert 0 <= x < 1 and 0 <= y < 1
            v.writerow(key + [i, x, y])
