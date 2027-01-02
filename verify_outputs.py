import torch, json, sys
from pathlib import Path

src = Path(sys.argv[1])
files = list(src.glob("s*.pt"))
assert len(files) == 20
torch.set_num_threads(2)
for f in files:
    d = torch.load(f, map_location="cpu", weights_only=True)
    stats = json.loads(f.with_suffix(".json").read_text())
    b, k = stats["b"], stats["shared"]
    x, y = d["trtllm"].float(), d["triton"].float()
    assert x.shape == y.shape == (40, b, 2048)
    rel = (y - x).flatten(1).norm(dim=1) / x.flatten(1).norm(dim=1)
    assert torch.allclose(rel, torch.tensor(stats["relative_l2"]), rtol=1e-5, atol=1e-8)
    assert torch.equal(
        (y - x).abs().flatten(1).amax(dim=1), torch.tensor(stats["max_abs"])
    )
    for h, ids, w in d["fixtures"]:
        assert ids.shape == w.shape == (b, 8) and h.shape == (b, 2048)
        assert ids.unique().numel() == 8 + (b - 1) * (8 - k)
        assert all(len(set(row.tolist())) == 8 for row in ids)
print("Verified 800 paired layer outputs, route counts and error metrics")
