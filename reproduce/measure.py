import json, sys, statistics as st
from pathlib import Path

src = Path(sys.argv[1])
rows = [json.loads(line) for line in (src / "steps.jsonl").read_text().splitlines()]
data = []
for r in rows:
    if not r["trace"]:
        continue
    b = r["batch"]
    assert (
        not r["prefill"]
        and r["tokens"] == r["padded"] == b
        and r["query"] == r["uniform"] == 1
    )
    a = json.loads((src / (r["trace"] + ".json")).read_text())["traceEvents"]
    graph = sum(x.get("name") == "cudaGraphLaunch" for x in a)
    assert graph == int(b == 1) and r["mode"] == ("FULL" if graph else "NONE")
    k = sorted([x for x in a if x.get("cat") == "kernel"], key=lambda x: x["ts"])
    routes = [
        x
        for x in k
        if ("routingIndicesDynBlockKernel" if b == 8 else "routingIndicesBlockKernel")
        in x["name"]
    ]
    assert len(routes) == 40
    times = []
    offsets = []
    ops = {
        x["args"]["External id"]: x["args"].get("Input Dims")
        for x in a
        if x.get("cat") == "cpu_op" and "External id" in x.get("args", {})
    }
    for layer, x in enumerate(routes):
        stream = [y for y in k if y["args"]["stream"] == x["args"]["stream"]]
        i = stream.index(x)
        group = stream[i - 1 : i + 4]
        names = [y["name"] for y in group]
        assert (
            len(names) == 5
            and "CuteSkinnyGemm" in names[0]
            and group[0]["args"]["grid"][0] == 256
        ), (b, layer, [n[:70] for n in names])
        assert (
            "256, 8," in names[1]
            and "swiGlu" in names[2]
            and all(n.startswith("bmm_Bf16") for n in names[2:4])
            and "finalizeKernelSmallBatch" in names[4]
        ), (b, layer, [n[:90] for n in names])
        if b > 1:
            assert ops[group[0]["args"]["External id"]] == [[b, 2048], [256, 2048]]
        offsets.append([round(y["ts"] - k[0]["ts"], 3) for y in group])
        times.append([y["dur"] for y in group])
    assert all(t > 0 for row in times for t in row)
    data.append(
        dict(
            batch=b,
            mode="FULL" if graph else "eager",
            tokens=b,
            layers_us=times,
            relative_start_us=offsets,
        )
    )
for b in (1, 2, 4, 8):
    group = [x for x in data if x["batch"] == b]
    print(b, len(group))
    assert len(group) == 3
    vals = []
    for x in group:
        g, r, a, c, f = [sum(col) / b for col in zip(*x["layers_us"])]
        vals.append([g, r, g + r, a + c, f, g + r + a + c + f])
    for col in zip(*vals):
        print("%.2f [%.2f-%.2f]" % (st.median(col), min(col), max(col)), end=" ")
    print()
Path("P03-trace.json").write_text(
    json.dumps(
        dict(
            columns=["gate", "topk", "gemm1_swiglu", "gemm2", "finalize"], samples=data
        ),
        indent=1,
    )
    + "\n"
)
