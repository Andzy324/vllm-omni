# Reproduce the comparison

Use one B200 with enough free memory for both backend weight layouts (120 GiB of expert weights plus overhead) and the environment listed in README.md. The tests used Python 3.12.13, NVIDIA driver 580.126.20 and CUDA 13.2 forward compatibility. Use huggingface_hub 2.9.0 for the hf command. Install CUDA builds of the listed packages. Use an empty working directory with the supplied scripts. Set MODEL_PATH to the downloaded snapshot containing the safetensors index. Keep all generated .pt files, logs and raw profiler traces private.

~~~bash
MODEL_PATH="$(hf download --quiet openbmb/MiniCPM-o-5_5 --revision 360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be)" || exit 1
test -f "$MODEL_PATH/config.json" || exit 1
export MODEL_PATH
export OMP_NUM_THREADS=4
mkdir full1 full2 paired
P04_SEED=137 python compare.py full1
P04_SEED=941 python compare.py full2
python summarize.py full1 40
python summarize.py full2 40
python combine.py
python paired.py paired
python paired_summary.py paired
python verify_outputs.py paired
python export_samples.py
mkdir repeat
python paired.py repeat
python verify_outputs.py repeat
python paired_summary.py repeat
cp repeat/operations.csv paired/replication_summary.csv
python compare_runs.py
~~~

Both profiler sweeps use the same fixture generator. The packaged script also checks input immutability for both seeds. The original seed 137 profiler sweep did not include that extra assertion. The full-call benchmark checks both seeds. The parser is specific to the measured kernel sequence. If kernels change, inspect the trace before using the numbers.
