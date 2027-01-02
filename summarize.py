import csv, json, sys, statistics as st
from pathlib import Path

src = Path(sys.argv[1])
L = int(sys.argv[2])
results = []
for path in sorted(src.glob("b*.json")):
    n, k = map(int, path.stem[1:].split("-k"))
    e = json.loads(path.read_text())["traceEvents"]
    ks = sorted((x for x in e if x.get("cat") == "kernel"), key=lambda x: x["ts"])
    assert not any("GraphLaunch" in x.get("name", "") for x in e)
    errors = json.loads(path.with_suffix(".errors").read_text())
    assert len(errors) == L
    i = 0
    values = {"trtllm": [], "triton": []}
    for j in range(6):
        for backend in list(values)[:: 1 if j % 2 == 0 else -1]:
            layers = []
            for _ in range(L):
                if backend == "trtllm":
                    pattern = [
                        "routingIndices",
                        "swiGlu",
                        "bmm_Bf16",
                        "finalizeKernelSmallBatch",
                    ]
                else:
                    if "direct_copy" in ks[i]["name"]:
                        assert L == 4
                        i += 1
                    pattern = [
                        "FillFunctor",
                        "fused_moe_kernel",
                        "act_and_mul_kernel",
                        "fused_moe_kernel",
                        "moe_sum",
                    ]
                group = ks[i : i + len(pattern)]
                assert len(group) == len(pattern) and all(
                    t in g["name"] for t, g in zip(pattern, group)
                ), (path, i, [g["name"][:70] for g in group])
                i += len(pattern)
                t = [g["dur"] for g in group]
                layers.append(
                    [
                        t[1],
                        t[2] if backend == "trtllm" else t[3],
                        0 if backend == "trtllm" else t[2],
                        sum(t),
                        t[1] + (t[2] if backend == "triton" else 0),
                    ]
                )
            values[backend].append([sum(c) / L for c in zip(*layers)])
    assert i == len(ks)
    for backend, data in values.items():
        med = [round(st.median(c), 3) for c in zip(*data)]
        results.append(
            [
                n,
                k if n > 1 else "-",
                backend,
                *med,
                round(
                    st.stdev(x[3] for x in data) / st.mean(x[3] for x in data) * 100, 2
                ),
                round(max(m[backend] for m in errors), 6),
            ]
        )
assert len(results) == 20
with (src / "summary.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "B",
            "shared",
            "backend",
            "gemm1_incl_fused_activation_us",
            "gemm2_us",
            "separate_activation_us",
            "all_kernels_us_per_layer",
            "gemm1_plus_swiglu_us",
            "cv_pct",
            "max_relative_l2",
        ]
    )
    w.writerows(results)
for a, b in zip(results[::2], results[1::2]):
    print(a[0], a[1], a[6], b[6], round(b[6] / a[6], 2))
