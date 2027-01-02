import json, csv, statistics as st, sys
from pathlib import Path

src = Path(sys.argv[1])
rows = [json.loads(p.read_text()) for p in sorted(src.glob("s*.json"))]
assert len(rows) == 20
with open(src / "operations.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "B",
            "shared",
            "dispatch",
            "TRTLLM_us_per_layer",
            "Triton_us_per_layer",
            "ratio_Triton_over_TRT",
            "TRT_seed137",
            "TRT_seed941",
            "Triton_seed137",
            "Triton_seed941",
            "worst_layer_relative_L2",
            "peak_abs_diff",
            "graph_vs_eager_max_abs",
        ]
    )
    for n in (1, 2, 4, 8):
        for k in [0] if n == 1 else [0, 4, 8]:
            data = [x for x in rows if x["b"] == n and x["shared"] == k]
            assert [x["seed"] for x in data] == [137, 941]
            for mode in ("eager", "graph"):

                def times(name):
                    return [st.median(x["times"][mode][name]) for x in data]

                a, b = times("trtllm"), times("triton")
                t, u = st.mean(a), st.mean(b)
                r = [
                    max(max(x[field]) for x in data)
                    for field in ["relative_l2", "max_abs"]
                ]
                gd = max(max(x["graph_max_abs"].values()) for x in data)
                w.writerow(
                    [n, k if n > 1 else "-", mode]
                    + [round(y, 6) for y in [t, u, u / t, *a, *b, *r, gd]]
                )
                print(n, k, mode, round(t, 2), round(u, 2), round(u / t, 3), gd)
print(
    "max relative",
    max(max(x["relative_l2"]) for x in rows),
    "max abs",
    max(max(x["max_abs"]) for x in rows),
)
