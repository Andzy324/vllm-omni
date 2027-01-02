import csv, statistics as st
from pathlib import Path


def read(directory):
    return list(csv.DictReader((Path(directory) / "summary.csv").open()))


a, b = read("full1"), read("full2")
assert len(a) == len(b) == 20
with open("matched.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "B",
            "shared",
            "backend",
            "gemm1_plus_swiglu_us",
            "gemm2_us",
            "kernel_total_us",
            "seed137_total_us",
            "seed941_total_us",
            "max_relative_l2",
        ]
    )
    for x, y in zip(a, b):
        key = ["B", "shared", "backend"]
        assert all(x[k] == y[k] for k in key)

        def pair(k):
            return [float(z[k]) for z in [x, y]]

        first = pair("gemm1_plus_swiglu_us")
        total = pair("all_kernels_us_per_layer")
        w.writerow(
            [x[k] for k in key]
            + [round(st.mean(c), 3) for c in [first, pair("gemm2_us"), total]]
            + total
            + [max(pair("max_relative_l2"))]
        )
