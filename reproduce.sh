#!/usr/bin/env bash
# Windowed (interval 6) vs dense (interval 1) Gemma 3 4B: four main cases + batch/prompt sweeps.
# Writes output/output.log, output/results.csv and output/{batch,prompt}_sweep.png
cd "$(dirname "$0")" || exit 1
HW=${HW:-configs/hardware-config/a100_80GB.yaml}
MODEL=${MODEL:-configs/model-config/gemma_3_4b_inf.yaml}
OUT=output
MEM=$OUT/LLM/memory-summary/memory_capacity_comparison.txt
mkdir -p "$OUT"; : > "$OUT/output.log"
echo "sweep,kind,out,prompt,batch,window,prefill_s,decode_s,peak_gib,oom" > "$OUT/results.csv"

run() {  # sweep kind interval out prompt batch [window]
  local sweep=$1 kind=$2 iv=$3 out=$4 prompt=$5 batch=$6 w=${7:-1024}
  rm -f "$MEM"
  res=$(RAPID_SEQ_LEN=$((prompt+out)) RAPID_DECODE_LEN=$out RAPID_WINDOW_SIZE=$w \
        RAPID_LOCAL_GLOBAL_INTERVAL=$iv RAPID_BATCH=$batch \
        python run_perf.py --hardware_config "$HW" --model_config "$MODEL" 2>&1)
  pre=$(sed -n 's/.*\[prefill\] time: \([0-9.]*\)s.*/\1/p' <<<"$res" | head -1)
  dec=$(sed -n 's/.*\[decode\] time: \([0-9.]*\)s.*/\1/p' <<<"$res" | head -1)
  peak=$(sed -n 's/.*Max peak memory usage (per gpu): \([0-9.]*\) GiB.*/\1/p' "$MEM" 2>/dev/null | head -1)
  grep -q WARN "$MEM" 2>/dev/null && oom=1 || oom=0
  { echo "=== $sweep $kind out=$out prompt=$prompt batch=$batch window=$w ==="
    grep -E "\[prefill\] time|\[kv-cache\]|Error" <<<"$res"
    grep -E "Max peak|WARN" "$MEM" 2>/dev/null; } >> "$OUT/output.log"
  echo "$sweep,$kind,$out,$prompt,$batch,$w,$pre,$dec,$peak,$oom" >> "$OUT/results.csv"
}

for c in win:6 dense:1; do
  kind=${c%:*}; iv=${c#*:}
  for out in 128 256; do
    run main "$kind" "$iv" $out 8192 16                                   # the four main cases
    for b in 4 8 16 32 40 48 56 64;       do run batch  "$kind" "$iv" $out 8192 $b; done   # batch sweep
    for p in 1000 1100 2048 4096 16384; do run prompt "$kind" "$iv" $out $p 16;   done   # prompt sweep
  done
done

for out in 128 256; do   # window sweep: prompt 8192, batch 16 (1024 comes from the main case)
  for w in 256 512 2048 4096 8192; do run window win 6 $out 8192 16 $w; done
done

python - <<'PY'
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
df = pd.read_csv("output/results.csv")
df["tok_s"] = df.decode_s / df.out
panels = [("prefill_s", "prefill time (s)"), ("tok_s", "decode time per token (s)"), ("peak_gib", "peak memory (GiB/GPU)")]
for sweep, xlabel in [("batch", "batch size"), ("prompt", "prompt length (tokens)")]:
    d = df[df.sweep.isin([sweep, "main"])]          # main rows are the shared base point
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (col, label) in zip(axs, panels):
        for (kind, out), g in d.groupby(["kind", "out"]):
            g = g.sort_values(sweep)
            x = g[sweep]
            ax.plot(x, g[col], marker="o", ls="-" if kind == "win" else "--",
                    lw=4 if out == 128 else 1.5, alpha=.5 if out == 128 else 1,
                    label=f"{'window' if kind == 'win' else 'dense'}, out={out}")
            bad = g[g.oom == 1]
            ax.scatter(bad[sweep], bad[col], c="red", marker="x", s=80, zorder=3)
        ax.set_xscale("log", base=2); ax.set_xlabel(xlabel); ax.set_ylabel(label); ax.grid(alpha=.3)
    axs[0].legend(title="red x = exceeds GPU memory", fontsize=8)
    fig.tight_layout(); fig.savefig(f"output/{sweep}_sweep.png", dpi=150)
# window-size sweep: windowed model vs the dense baseline (dashed horizontal lines)
d = df[(df.kind == "win") & df.sweep.isin(["window", "main"])]
dense = df[(df.kind == "dense") & (df.sweep == "main")]
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
for ax, (col, label) in zip(axs, panels):
    for out, g in d.groupby("out"):
        c, g = f"C{int(out == 256)}", g.sort_values("window")
        ax.plot(g.window, g[col], marker="o", color=c, lw=4 if out == 128 else 1.5,
                alpha=.5 if out == 128 else 1, label=f"window, out={out}")
        ax.scatter(g[g.oom == 1].window, g[g.oom == 1][col], c="red", marker="x", s=80, zorder=3)
        ax.axhline(dense[dense.out == out][col].iloc[0], color=c, ls="--", label=f"dense, out={out}")
    ax.set_xscale("log", base=2); ax.set_xlabel("window size (tokens)"); ax.set_ylabel(label); ax.grid(alpha=.3)
axs[0].legend(title="red x = exceeds GPU memory", fontsize=8)
fig.tight_layout(); fig.savefig("output/window_sweep.png", dpi=150)
PY
echo "done: see $OUT/"
