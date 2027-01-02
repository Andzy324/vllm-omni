# P04 matched B200 comparison

[Claim](https://github.com/vllm-project/vllm-omni/issues/13382#issuecomment-8231226735) · [Maintainer request](https://github.com/vllm-project/vllm-omni/issues/13382#issuecomment-8231385534) · [Full calls](paired/operations.csv) · [Kernel breakdown](matched.csv)

Keep FlashInfer TRT-LLM as the baseline. The built-in Triton path did not beat it in this sweep. Each path used identical per-layer expert IDs, routing weights, hidden states and checkpoint weights with backend-specific weight layouts. This does not evaluate the SM120 prototype.

## Complete pre-routed calls at B=2

Times in µs/layer for the full batch. Each entry is the mean of two seed medians.

| Shared IDs | TRT-LLM eager | Triton eager | TRT-LLM graph | Triton graph |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 94.50 | 140.43 | 23.64 | 31.39 |
| 4 | 95.07 | 140.84 | 20.25 | 28.86 |
| 8 | 94.89 | 142.26 | 16.66 | 27.62 |

Each measurement uses CUDA events around a sequence of 40 independent pre-routed calls on one stream. All per-call sorting, layout handling, activation and reduction performed by the backend are inside. IDs and weights are supplied, excluding the gate, top-k selection and one-time model weight prepacking. Eager includes gaps from host dispatch. Graph captures all 40 independent calls with static fixtures, including sizes outside the stock serving graph. These are isolated replay timings. Neither mode measures serving TPOT.

Eager and graph each have four initial discarded measurements and 20 measured pairs per seed, alternating backend order. Compare with the [separate profiler experiment](KERNELS.md) for individual kernel times. GPU kernel durations in that experiment do not include host gaps and should not be subtracted from the event numbers. The CPU-side weight cast in the initial four-layer smoke was removed before the 40-layer measurements.

## Output checks

For each of 2 seeds × 10 cases × 40 layers, the finalized BF16 output was saved for both paths outside the timed interval. Each pair was checked on CPU against the GPU error statistics. The largest relative L2 norm of the Triton difference versus TRT-LLM was 0.005911 and the largest absolute difference was 0.00390625. Each backend reproduced its own eager results in the graph check. No logits or turn-level parity is implied.

## Environment and protocol

One B200, vLLM 0.36.0, PyTorch 2.14.0+cu130, FlashInfer 0.7.6.post1. Source tensors use the BF16 routed experts from all 40 layers of openbmb/MiniCPM-o-5_5 revision 360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be. Synthetic layer inputs and top-8 routes use seeds 137 and 941. For B>1 each token shares 0, 4 or 8 expert IDs with every other token. Remaining IDs are disjoint. vLLM used its fallback Triton configuration because no tuning file matched B200 E=256 N=512.

After a target is agreed, compare the proposed change against TRT-LLM with captured routes and a separate live audio validation of latency, logits and Listen/Speak decisions. No upstream change is proposed from these timings alone.

Codex helped prepare and run the measurements, verify outputs and summarize results.

## Inspect the data

[Reproduction commands](REPRODUCE.md) · [Kernel protocol](KERNELS.md) · [800 timed pairs](paired/samples.csv) · [800 output comparisons](paired/errors.csv)

For each backend, take the median over pairs 1–20 within each seed, batch size, overlap and execution mode, then average the two seed medians. At B=1 the overlap column in the detailed tables uses 0 as a placeholder. Layers are zero-indexed. The error tables contain numerical comparisons only. Combined outputs and fixtures were retained locally.

The live P03 baseline uses the monolithic TRT-LLM path with router logits. This comparison uses the pre-routed API so both paths see identical expert assignments. A serving graph change would affect the entire Thinker forward, so its benefit must be reported separately from MoE kernel timings.

## Fresh-process repeat

[Repeat samples](paired/replication.csv) · [Repeat summary](paired/replication_summary.csv)

A second invocation of paired.py used the same two seeds and 800 layer inputs. Every input, route and combined output matched the original exactly within each backend. This is a repeatability check on the same fixtures. Triton remained slower in all 20 aggregated full-call comparisons. At B=2 the largest absolute change in a backend's reported time relative to the first process was 1.52% in eager mode and 0.18% in graph mode. The table above retains the original measurements. The kernel trace was not rerun.
