# Reproduction on a single B200

Use the [R04 recipe](https://github.com/vllm-project/vllm-omni/blob/ff14d870a5c4e4cbd5b3205d387b918c68ec46d1/recipes/OpenBMB/MiniCPM-o-5_5-B200.md) for installation and driver details. The runtime checkout was vllm-project/vllm-omni 683a56f9c8809318a6e90453ea559507f8092214. Use Ubuntu 24.04, Python 3.12.13, vLLM 0.36.0, PyTorch 2.14.0+cu130, FlashInfer 0.7.6.post1 and Transformers 5.25.1. The tested driver was 580.126.20 with CUDA 13.2 forward compatibility. The editable checkout emitted a version mismatch warning. Use one visible B200 with sufficient free memory and CUDA profiler support.

The stock vllm_omni/deploy/minicpmo_5_5.yaml profile runs the BF16 Thinker alone with TP1, 32,768 context and eight slots. Review the checkpoint code and local hooks before use. The sitecustomize loader instruments the pinned model forward in memory. Keep PYTHONPATH scoped to the server command. The instrumentation uses torch.profiler with CUDA, CPU and shapes. Keep raw outputs local.

## Main sweep

Set P03_DIR to this unpacked directory. Run from the checkout root. Use the same MODEL_PATH, OUT and P03_DIR in both shells. Keep the primary results and any new outputs in separate directories.

~~~bash
export P03_DIR=/path/to/unpacked/evidence
export MODEL_PATH="$(hf download openbmb/MiniCPM-o-5_5 --revision 360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be)"
export VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=thinker_tp1
export OUT="$(mktemp -d)"
echo "$OUT"
export OMP_NUM_THREADS=4
PYTHONPATH="$P03_DIR/reproduce/profile_repeat" vllm serve "$MODEL_PATH" --omni --trust-remote-code --host 127.0.0.1 --port 18096 --stage-init-timeout 1800 --init-timeout 1800
~~~

After the service is ready, run in the client shell with the exported values from the server shell.

~~~bash
curl -fsS http://127.0.0.1:18096/health
python "$P03_DIR/reproduce/repeat_client.py" "$OUT"
(cd "$OUT" && python "$P03_DIR/reproduce/repeat_measure.py" "$OUT")
~~~

The client verifies the SHA-256 of tests/assets/minicpmo_4_5/response_required_16k.wav. It streams mono 16 kHz PCM16 in paced one-second chunks with text responses, temperature 0, force_listen_count 5 and ls_speak_threshold 0.0. It synchronizes concurrent clients before streaming and before commit. The order is 1/2/8/4, 2/4/1/8, 4/8/2/1, 8/1/4/2. Output text can vary. The scripts validate the observed profile on this build. If the scheduler never reaches a target for nine eligible steps or the kernel changes, inspect the raw traces before comparing results.

## Other runs

Restart the server with a fresh OUT for each row and replace the profile hook directory and port in the commands above. Run scripts from reproduce with the same argument convention. Use normal Python with assertions enabled.

| Experiment | Hook directory | Port | Client and arguments | Extraction |
| --- | --- | ---: | --- | --- |
| Pilot | profile | 18096 | p03_client.py "$OUT" 1 2 4 8 | measure.py |
| B=2 only | profile_repeat | 18172 | b2_client.py "$OUT" | b2_measure.py |
| B=2 with overlap | profile_overlap | 18229 | overlap_client.py "$OUT" | overlap_measure.py |

For the overlap case run analyze_overlap.py "$OUT" followed by stratify.py "$OUT" from the overlap output directory. The control is triggered after the first pair's ninth eligible step. control.csv contains the replay results. Run check_kernels.py with the four raw directories as positional arguments to verify dispatch variants. Do not share raw directories.

## Offline analysis

Copy the four extracted P03 JSON files into a separate analysis directory. Run the following from that directory to regenerate the primary CSVs and round summaries. The same commands work on copies of the included filtered JSON files with only the Python standard library.

~~~bash
python "$P03_DIR/reproduce/stability.py"
python "$P03_DIR/reproduce/breakdown.py"
python "$P03_DIR/reproduce/b2_analysis.py"
~~~
