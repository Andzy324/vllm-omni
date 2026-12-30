from pathlib import Path
import statistics as st, json, csv, sys


def get(path):
    return [s for s in json.loads(Path(path).read_text())["samples"] if s["batch"] == 2]


def analysis(data):
    results = []
    for r in sorted(set(s["round"] for s in data)):
        group = [s for s in data if s["round"] == r]
        assert len(group) == 3
        vals = []
        for x in group:
            g, t, m1, m2, f = [sum(c) / 2 for c in zip(*x["layers_us"])]
            vals.append([g + t, m1 + m2, f, g + t + m1 + m2 + f])
        row = [st.median(c) for c in zip(*vals)]
        print(r, *(round(y, 2) for y in row))
        results.append(row)
    for name, c in zip(["routing", "experts", "finalize", "sum"], zip(*results)):
        print(
            name,
            "median, CV, min, max",
            *(
                round(x, 2)
                for x in [st.median(c), 100 * st.stdev(c) / st.mean(c), min(c), max(c)]
            ),
        )
    return results


old = get("P03-repeat-trace.json")
for j in range(3):
    a = [[row[2] + row[3] for row in s["layers_us"]] for s in old[j::3]]
    ref = [st.median(c) for c in zip(*a[:3])]
    diffs = [v - u for u, v in zip(ref, a[3])]
    print(
        "step",
        3 * (j + 1),
        "slower layers",
        sum(x > 0 for x in diffs),
        "median increase per layer",
        round(st.median(diffs), 2),
    )
if "--pilot" in sys.argv:
    sys.exit()
new = get("P03-b2-trace.json")
assert len(new) == 18
with open("P03-b2.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["group", "round", "routing", "experts", "finalize", "sum"])
    for name, data in [("mixed", old), ("dedicated", new)]:
        print(name)
        for i, row in enumerate(analysis(data), 1):
            w.writerow([name, i] + [round(y, 3) for y in row])
