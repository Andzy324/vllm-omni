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
    print(r["trace"], flush=True)
    assert r["group"].endswith(f"-b{b}")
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
            round=int(r["group"][1]),
            batch=b,
            mode="FULL" if graph else "eager",
            tokens=b,
            layers_us=times,
            relative_start_us=offsets,
        )
    )
from collections import Counter

clients = [
    json.loads(line) for line in (src / "clients.jsonl").read_text().splitlines()
]
assert len(clients) == 16 and all(
    x["target"] == len(x["responses"]) and all(x["responses"]) for x in clients
)
print(Counter((s["round"], s["batch"]) for s in data))
assert len(data) == 48
Path("P03-repeat-trace.json").write_text(
    json.dumps(
        dict(
            columns=["gate", "topk", "gemm1_swiglu", "gemm2", "finalize"], samples=data
        ),
        indent=1,
    )
    + "\n"
)
