# Sliding-window attention (Gemma 3 4B) in RAPID-LLM

Compares Gemma 3 4B with sliding-window attention (5 local layers per 1 global) against a dense baseline (every layer global): prefill time, decode time per token, and peak memory.

## Variables to set

`config.py` reads these environment variables and uses them instead of the values in the model yaml. Set environment variables to simulate Gemma 3 4B in any configuration.

| Variable | Sets | Meaning | Values to use |
|---|---|---|---|
| `RAPID_SEQ_LEN` | `seq_len` | **prompt + output** tokens | 8320 (8192 + 128), 8448 (8192 + 256) |
| `RAPID_DECODE_LEN` | `decode_len` | output tokens generated | 128, 256 |
| `RAPID_BATCH` | `global_batch_size` | batch size | 16 |
| `RAPID_WINDOW_SIZE` | `attention.window.window_size` | window *w* in tokens | 1024 |
| `RAPID_LOCAL_GLOBAL_INTERVAL` | `attention.window.local_global_interval` | every Nth layer is global | set 6 for 5 local per 1 global layer, **set as 1 for dense baseline** |

Prefill length is `RAPID_SEQ_LEN - RAPID_DECODE_LEN`, so keep `RAPID_SEQ_LEN` equal to prompt + output.

## Fixed settings

- **Model yaml** (`gemma_3_4b_inf.yaml`): needs the `attention.window` block, since the window variables only override keys inside it. Also `run_type: inference`, `head_dim: 256`, `use_flashattention: false`.
- **Hardware yaml**: use the analytical backend (`execution_backend: model: analytical`) with `ring` network topologies. Keep it identical across all runs, including `parallelism.tp`. For a run simulating 1 GPU, use `parallelism.tp=1`.

## Run one case

```bash
RAPID_SEQ_LEN=8320 RAPID_DECODE_LEN=128 RAPID_BATCH=16 \
RAPID_WINDOW_SIZE=1024 RAPID_LOCAL_GLOBAL_INTERVAL=6 \
python run_perf.py \
  --hardware_config configs/hardware-config/a100_80GB.yaml \
  --model_config configs/model-config/gemma_3_4b_inf.yaml
```

Set those variables to whatever you want to test.

For the dense baseline, set `RAPID_LOCAL_GLOBAL_INTERVAL=1`.

## Run everything

```bash
bash reproduce.sh
```

Runs the four main cases (windowed and dense, output 128 and 256) plus batch, prompt and output-length sweeps (40 runs, about 8 minutes). Needs `pandas` and `matplotlib`. Everything is written to `output/`:

- `output.log`: per-run results
- `results.csv`: one row per run
- `batch_sweep.png`, `prompt_sweep.png`, `output_sweep.png`: timing and memory plots for a sweep of batch size, prompt size, and output size.

For one run, read results for prefill time and decode time from the `[prefill] time` and `[decode] time` line printed by each run. Time per token is decode time divided by `decode_len` and read memory results from `output/LLM/memory-summary/memory_capacity_comparison.txt`, on the `Max peak memory usage` line. A `[WARN]` line means the run exceeds GPU capacity; the timing is still computed but would not fit on a real GPU.
