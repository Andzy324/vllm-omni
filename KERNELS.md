# P04 B200 local backend comparison

[Claim](https://github.com/vllm-project/vllm-omni/issues/13382#issuecomment-8231226735) · [Amy's guidance](https://github.com/vllm-project/vllm-omni/issues/13382#issuecomment-8230980163) · [Full breakdown](matched.csv)

**Local preliminary evidence only.** Neither seed showed a win for vLLM's default Triton path over pre-routed FlashInfer TRT-LLM. B=1 is very close. Keep the existing default. These measurements do not evaluate the RTX contributor's prototype.

## Protocol

- One B200, PyTorch 2.14.0+cu130, vLLM 0.36.0, FlashInfer 0.7.6.post1. Actual BF16 expert weights for all 40 layers of openbmb/MiniCPM-o-5_5 at 360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be. Source gate/up and down matrices kept for Triton, cloned and converted with the vLLM layout utility for TRT-LLM.
- Synthetic normal hidden states and softmax weights rounded through BF16. Each token has eight experts. k common IDs are shared across the whole batch and all remaining slots are distinct. Within each layer and batch, the input tensor and routing weight values are fixed across overlap patterns. Each backend receives the same preselected IDs and weights. No router projection or live server in these measurements.
- Two independently launched processes with seeds 137 and 941. The second explicitly checks all fixture tensors for mutations. Each case warms up three times per backend, then alternates order over six paired eager sweeps. For each sweep sum kernel durations and divide by 40. The CSV averages two seed medians. Units are microseconds per layer for a batch. For Triton the separate activation is added to GEMM1 before computing each median. Totals include backend-specific setup and combine kernels. There is no end-to-end timing here. Earlier four-layer smoke data are excluded.
- Layer outputs were finite and compared with an FP32 reference using the same inputs, BF16 checkpoint values and route weights. Worst relative L2 norms were 0.003033 for TRT-LLM and 0.005346 for Triton. These are expert output checks only. The 0.02 script guard is a gross error check, not an upstream tolerance. No logits or Listen/Speak equivalence claim. See [the complete operation and paired output follow-up](README.md).
- vLLM warned that no tuned B200 config was installed for E=256, N=512. Results apply to the installed fallback configuration. No backend switch or upstream PR justified. Follow up with actual captured activations, routing weights and IDs, retain separate live audio checks, and compare logits and decisions before proposing a change.

