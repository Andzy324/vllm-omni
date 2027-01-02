import torch, json, statistics as st, csv
from pathlib import Path

torch.set_num_threads(2)
out = Path("paired/replication.csv")
data = []
for f in sorted(Path("repeat").glob("s*.pt")):
    g = Path("paired") / f.name
    x, y = [torch.load(p, weights_only=True, map_location="cpu") for p in (g, f)]
    a, b = [json.loads(p.with_suffix(".json").read_text()) for p in (g, f)]
    assert len(x["fixtures"]) == len(y["fixtures"]) == 40
    for row, other in zip(x["fixtures"], y["fixtures"]):
        assert all(torch.equal(u, v) for u, v in zip(row, other))
        ids = row[1].tolist()
        assert all(
            len(set(r) & set(t)) == b["shared"]
            for i, r in enumerate(ids)
            for t in ids[:i]
        )
    for backend in ["trtllm", "triton"]:
        assert torch.equal(x[backend], y[backend]), (backend, f)
        assert a["graph_max_abs"][backend] == b["graph_max_abs"][backend] == 0
    for mode in ["eager", "graph"]:
        for j in range(20):
            data.append(
                [
                    b["seed"],
                    b["b"],
                    b["shared"],
                    mode,
                    j + 1,
                    *[b["times"][mode][k][j] for k in ["trtllm", "triton"]],
                ]
            )
assert len(data) == 800
with out.open("w") as stream:
    w = csv.writer(stream)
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
    w.writerows(data)
print(
    "All 800 paired inputs and combined outputs match the original run exactly within each backend."
)
for a, b in zip(
    csv.DictReader(open("paired/operations.csv")),
    csv.DictReader(open("repeat/operations.csv")),
):
    assert (a["B"], a["shared"], a["dispatch"]) == (b["B"], b["shared"], b["dispatch"])
    if b["B"] == "2":
        print(
            b["shared"],
            b["dispatch"],
            [
                round(100 * (float(b[k]) / float(a[k]) - 1), 3)
                for k in ["TRTLLM_us_per_layer", "Triton_us_per_layer"]
            ],
        )
