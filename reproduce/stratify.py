import csv, json, statistics as st, sys
from pathlib import Path

src = Path(sys.argv[1])
trace = json.load(open("P03-overlap-trace.json"))["samples"]
assert len(trace) == 18
rows = list(csv.DictReader((src / "serving.csv").open()))
assert len(rows) == len(trace)
agg = []
layer = []
for i, (row, s) in enumerate(zip(rows, trace)):
    key = row["sample"]
    assert key == f"r{s['round']}-b2-step{3 * (1 + i % 3)}"
    overlap = json.loads((src / (key + ".overlap")).read_text())
    assert len(overlap) == 40 and all(0 <= a <= 8 for a in overlap)
    layer.extend((a, (t[2] + t[3]) / 2) for a, t in zip(overlap, s["layers_us"]))
    g, r, x, y, f = [sum(col) / 2 for col in zip(*s["layers_us"])]
    assert abs(x + y - float(row["experts_us_per_token"])) < 1e-5
    agg.append(
        [
            s["round"],
            3 * (1 + i % 3),
            st.mean(overlap),
            g + r,
            x + y,
            f,
            g + r + x + y + f,
        ]
    )
with open("P03-routing.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        ["round", "step", "shared_mean", "routing", "experts", "finalize", "sum"]
    )
    w.writerows([[round(n, 4) for n in line] for line in agg])
for j in [3, 4, 5, 6]:
    x = [row[2] for row in agg]
    y = [row[j] for row in agg]
    print(
        j,
        "corr",
        round(st.correlation(x, y), 4),
        "slope",
        round(st.linear_regression(x, y).slope, 3),
        "range",
        min(y),
        max(y),
    )
for a in range(9):
    y = [t for k, t in layer if k == a]
    if y:
        print(a, len(y), round(st.median(y), 3))
for i in range(1, 7):
    x = [row[2] for row in agg if row[0] != i]
    y = [row[4] for row in agg if row[0] != i]
    print("omit", i, round(st.correlation(x, y), 4))
