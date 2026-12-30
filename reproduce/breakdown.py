import statistics as st, json, csv
from pathlib import Path

new = json.loads(Path("P03-repeat-trace.json").read_text())["samples"]
with open("P03-samples.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "batch",
            "round",
            "eligible_step",
            "gate",
            "topk",
            "gemm1_swiglu",
            "gemm2",
            "finalize",
            "sum",
        ]
    )
    for b in (1, 2, 4, 8):
        samples = [x for x in new if x["batch"] == b]
        vals = []
        for i, s in enumerate(samples):
            t = [sum(c) / b for c in zip(*s["layers_us"])]
            vals.append(t)
            w.writerow(
                [b, s["round"], 3 * (1 + i % 3)] + [round(y, 3) for y in t + [sum(t)]]
            )
        totals = [sum(t) for t in vals]
        share = [(v[2] + v[3]) / sum(v) for v in vals]
        print(
            b,
            "expert shares (min,median,max)",
            *[round(100 * y, 1) for y in (min(share), st.median(share), max(share))],
        )
        print("component stdev", *[round(st.stdev(c), 2) for c in zip(*vals)])
        print("sum by step", *[round(st.median(totals[i::3]), 1) for i in range(3)])
