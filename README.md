# MiniCPM-o 5.5 routed MoE decode on one NVIDIA B200

[P03 request](https://github.com/vllm-project/vllm-omni/issues/13382#issuecomment-8226594161) · [Deployment recipe](https://github.com/vllm-project/vllm-omni/pull/13461) · [Reproduction](REPRODUCE.md)

The two routed expert BMMs took 59.7–71.9% of the five measured kernels across the 48 main samples. At B=2 the time varied with the overlap between the two tokens' top-8 experts. For future comparisons I would match routing assignments as well as batch size and execution mode.

## Main serving sweep

One fresh process, four rounds with different orders, 60 completed sessions. Each round samples eligible steps 3, 6 and 9 for each actual B. Every sampled request contributes one token with no prefill or padding. Times are GPU µs per decoded token across 40 routed layers. Take the median of three forwards per round, then the median of the four round medians. Compute totals before taking medians. The CV is the sample standard deviation of round medians divided by their mean.

| Actual B | Dispatch | Forwards | Tokens | Routing incl. gate | Experts | Finalize | Total | Total CV |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | FULL graph | 12 | 12 | 245.89 | 686.55 | 165.07 | 1097.24 | 0.26% |
| 2 | eager | 12 | 24 | 124.89 | 319.92 | 85.26 | 526.31 | 11.16% |
| 4 | eager | 12 | 48 | 66.00 | 224.36 | 46.89 | 335.62 | 4.49% |
| 8 | eager | 12 | 96 | 37.60 | 162.14 | 28.82 | 229.35 | 3.44% |

[Filtered main trace](P03-repeat-trace.json) · [Per-forward components](P03-samples.csv) · [Round medians and ranges](P03-stability.csv)

## Attribution and limits

The server selected TrtLlmBf16ExpertsMonolithic through FlashInfer. Every sampled forward contained 40 same-stream sequences of five kernels. CuTe DSL CuteSkinnyGemm projects to 256 logits. Eager CPU shapes were [B, 2048] and [256, 2048]. The matching grid and position before routing identify the projection in graph replay. Routing selects eight experts per token. Both SM100 BMMs use BF16 with FP32 accumulation and tile 128×8×128. GEMM1 includes SwiGLU. GEMM2 applies the down projection. The table gives schedule variants verified on the traces.

| B | Routing | GEMM1 | GEMM2 | Combine |
| --- | --- | --- | --- | --- |
| 1 | routingIndicesBlockKernel | schedS | schedS | finalizeKernelSmallBatch |
| 2 | routingIndicesBlockKernel | schedS | schPd2x1x2x3 | finalizeKernelSmallBatch |
| 4 | routingIndicesBlockKernel | schPd2x1x2x3 | schPd2x1x2x3 | finalizeKernelSmallBatch |
| 8 | routingIndicesDynBlockKernel | schPd2x1x2x3 | schPd2x1x2x3 | finalizeKernelSmallBatch |

**Token movement.** The visible finalize stage combines outputs and includes reduction. The traces show no separate dispatch kernel in these groups. Data movement inside routing and GEMMs cannot be timed independently from these events. Finalize is the observed combine cost. Pure movement time remains unavailable. No zero-cost assumption is made.

Each B=1 sample had FULL dispatch and one cudaGraphLaunch. Larger samples had NONE dispatch and no graph launch. Batch size, token content and execution mode change together. The results cannot isolate graph speedup. Summed durations omit shared experts, attention, idle gaps and the rest of the model. Other work can overlap. Profiling synchronizes the GPU and can perturb timing. The measured sums are neither end-to-end latency nor the fraction of total decode time.

## Separate processes and controls

- [Pilot](P03-trace.json) — 15 sessions, 12 forwards, 45 tokens. Medians for B=1/2/4/8 were 1096.67, 528.93, 318.13 and 225.55 µs/token. Sampling counted eligible steps globally per actual B. The main sweep reset the counter for each requested group.
- [Dedicated B=2](P03-b2-trace.json) — 12 sessions, 18 forwards, 36 tokens. Six round medians ranged from 518.64 to 619.89 µs/token with a median of 606.00 and CV of 8.08%. Expert CV was 11.80% and routing CV was 0.64%. [Round data](P03-b2.csv).
- [Routing capture](P03-overlap-trace.json) — 12 sessions, 18 eager forwards, 36 tokens. For each layer we counted common IDs in the two top-8 sets returned by FlashInfer routing_replay_out. Mean overlap across layers ranged from 1.15 to 8.00. Expert time ranged from 310.82 to 448.03 µs/token. Pearson r was −0.9990 across forwards and −0.9993 to −0.9983 when leaving out one pair at a time. Observations within a session are dependent. One forward also cloned hidden states for replay. Earlier runs did not record expert IDs. [Forward data](P03-routing.csv).
- [Fixed-input replay](P03-control.csv) — Outside serving, reuse the hidden states and weights from each layer in the first pair's ninth eligible step. Keep score values fixed and vary the selected IDs from a seeded pool of 16 per layer. Warm up each case and verify the selected overlap. Run all six permutations of the three cases in shuffled order. Only the two BMMs are timed here. Outputs are discarded. This experiment supports an effect of routing assignments. It does not isolate cache, memory traffic or scheduling effects.

| Shared of 8 | Unique experts | Median expert µs/token | Range over six replays |
| ---: | ---: | ---: | ---: |
| 0 | 16 | 452.15 | 450.45–454.19 |
| 4 | 12 | 388.67 | 387.60–390.50 |
| 8 | 8 | 307.13 | 306.90–308.91 |

The four serving processes together provided 99 completed sessions, 96 sampled forwards, 297 sampled tokens and 19,200 selected kernel events. These counts exclude fixed-input replay. No B=16 serving override was used. The [RTX PRO 6000 run](https://github.com/vllm-project/vllm-omni/issues/13382#issuecomment-8230701688) used the same checkpoint, BF16 TP1 and B=1/2/4/8 targets, with offline text prompts and FlashInfer CUTLASS. This B200 run used live audio sessions and FlashInfer TRT-LLM, so the timings aren’t directly comparable.

## Trace schema

Each JSON has a columns array and chronologically ordered samples. For each sample the 40 rows in layers_us and relative_start_us follow layer order. Columns are gate, top-k, GEMM1, GEMM2 and finalize. Start offsets are relative to the first recorded GPU kernel in that forward. Sum the desired durations and divide by actual B. The files retain the selected events only. Raw profiler metadata and client logs are excluded.

Codex assisted with measurement scripts, local execution, trace analysis and writing.
