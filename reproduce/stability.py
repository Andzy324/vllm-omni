import json, statistics as st, csv
from pathlib import Path


def read(name):
    return json.loads(Path(name).read_text())["samples"]


def values(s):
    g, r, a, c, f = [sum(col) / s["batch"] for col in zip(*s["layers_us"])]
    return [g + r, a + c, f, g + r + a + c + f]


def grouped(data, b):
    return [values(s) for s in data if s["batch"] == b]


def med(rows):
    return [st.median(x) for x in zip(*rows)]


pilot = read("P03-trace.json")
new = read("P03-repeat-trace.json")
assert sum(s["tokens"] for s in new) == 180
with open("P03-stability.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "batch",
            "component",
            "pilot",
            "round1",
            "round2",
            "round3",
            "round4",
            "median_of_rounds",
            "round_cv_pct",
            "pilot_delta_pct",
            "sample_min",
            "sample_max",
            "sample_cv_pct",
        ]
    )
    for b in [1, 2, 4, 8]:
        base = med(grouped(pilot, b))
        rounds = []
        for i in range(1, 5):
            group = grouped([s for s in new if s["round"] == i], b)
            assert len(group) == 3
            rounds.append(med(group))
        for name, old, arr, raw in zip(
            ["routing", "experts", "finalize", "sum"],
            base,
            zip(*rounds),
            zip(*grouped(new, b)),
        ):
            m = st.median(arr)
            cv = lambda x: 100 * st.stdev(x) / st.mean(x)
            w.writerow(
                [b, name]
                + [
                    round(x, 2)
                    for x in [
                        old,
                        *arr,
                        m,
                        cv(arr),
                        100 * (m / old - 1),
                        min(raw),
                        max(raw),
                        cv(raw),
                    ]
                ]
            )
