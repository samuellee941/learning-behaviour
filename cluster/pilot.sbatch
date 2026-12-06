#!/bin/bash
#SBATCH --account=ssd
#SBATCH --partition=ssd-gpu
#SBATCH --qos=ssd
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --job-name=lb-pilot
#SBATCH --output=/scratch/midway3/samuellee/lb/logs/%j_pilot.out
#
# Brief 04 - pilot run (init seed 0, data seed 0) with full recording.
# Preflight (determinism/speed selection + GPU snapshot-writer check) and the pilot
# run inside this one job. Abort loudly on any preflight failure.

set -uo pipefail

abort() {
    echo "=== ABORT: $* ==="
    exit 1
}

# shellcheck disable=SC1090
source "$HOME/learning-behaviour/cluster/env.sh" || abort "cannot source cluster/env.sh"
cd "$LB_CODE" || abort "cannot cd to $LB_CODE"

DET_STEPS=100
DET_TIMEOUT=900                       # per determinism probe (2 x DET_STEPS steps)
PILOT_STEPS=10000
DET_OUT="$LB_RUNS/_detcheck"
PRE_OUT="$LB_RUNS/_preflight"
PILOT_DIR="$LB_RUNS/pilot_i0_d0"
RESULTS="$DET_OUT/results.tsv"

echo "=== job $SLURM_JOB_ID on $(hostname) at $(date -Is) ==="

# ------------------------------------------------------------------ preflight: environment
echo "--- GPU / versions ---"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || abort "nvidia-smi failed"
python - <<'PY' || abort "torch import / CUDA check failed"
import sys, torch
print("python              ", sys.version.split()[0])
print("torch               ", torch.__version__)
print("torch.version.cuda  ", torch.version.cuda)
print("cuda available      ", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("no CUDA device visible")
print("device              ", torch.cuda.get_device_name(0))
PY
echo "--- quota (before) ---"
quota 2>&1 | head -12

# ------------------------------------------------------------------ preflight: determinism + speed
mkdir -p "$DET_OUT" || abort "cannot create $DET_OUT"
: > "$RESULTS"

echo "--- determinism / speed probes (${DET_STEPS} steps, recording off, pilot shape) ---"
for attn in naive fused; do
    for comp in false true; do
        tag="${attn}_compile-${comp}"
        log="$DET_OUT/det_${tag}.log"
        probe="$DET_OUT/probe_${tag}"
        rc=0
        timeout "$DET_TIMEOUT" python scripts/determinism_check.py configs/preflight.json \
            --out "$probe" --steps "$DET_STEPS" \
            --attention-impl "$attn" --compile "$comp" > "$log" 2>&1 || rc=$?
        if [ "$rc" -ne 0 ]; then
            echo "  $tag : SKIPPED (exit $rc)"
            echo "    last lines of $log:"
            tail -n 5 "$log" | sed 's/^/      /'
            printf '%s\t%s\t%s\t%s\t%s\n' "$attn" "$comp" "error" "0" "False" >> "$RESULTS"
            rm -rf "${probe:?}"
            continue
        fi
        wall=$(grep -E '^wall clock' "$log" | sed -E 's/.*,[[:space:]]*([0-9.]+)s.*/\1/')
        bitwise=$(grep -F 'bitwise identical' "$log" | awk '{print $3}')
        maxabs=$(grep -F 'max |delta theta|' "$log" | awk '{print $4}')
        sps=$(awk -v s="$DET_STEPS" -v w="${wall:-0}" 'BEGIN{ if (w+0>0) printf "%.4f", s/(w+0); else printf "0" }')
        if [ -z "$bitwise" ] || [ "$sps" = "0" ]; then
            echo "  $tag : SKIPPED (unparseable output)"
            printf '%s\t%s\t%s\t%s\t%s\n' "$attn" "$comp" "error" "0" "False" >> "$RESULTS"
            rm -rf "${probe:?}"
            continue
        fi
        echo "  $tag : ${sps} steps/s (second run ${wall}s) | max |dtheta| = ${maxabs} | bitwise = ${bitwise}"
        printf '%s\t%s\t%s\t%s\t%s\n' "$attn" "$comp" "ok" "$sps" "$bitwise" >> "$RESULTS"
        rm -rf "${probe:?}"
    done
done

echo "--- selection ---"
python cluster/select_config.py < "$RESULTS" > "$DET_OUT/choice.sh" \
    || abort "no usable configuration from the determinism probes"
# shellcheck disable=SC1090
source "$DET_OUT/choice.sh" || abort "cannot read the selection"
echo "chosen: attention_impl=$CHOICE_ATTN compile=$CHOICE_COMPILE (bitwise deterministic: $CHOICE_DET)"
awk -v sps="$CHOICE_SPS" -v n="$PILOT_STEPS" 'BEGIN{
    s = n / sps;
    printf "projected pilot wall time: %.0f s = %.2f h at %.2f steps/s (recording OFF in the probe;\n", s, s/3600, sps;
    printf "  with recording on expect up to ~1.3x, i.e. ~%.2f h)\n", 1.3*s/3600;
}'

# ------------------------------------------------------------------ preflight: snapshot writer on GPU
echo "--- snapshot writer on GPU (30-step pilot-shape run with recording) ---"
rm -rf "${PRE_OUT:?}"
python -m lb.train --config configs/pilot.json --run-dir "$PRE_OUT" \
    --run-id preflight_snapshot \
    --train-data "$LB_DATA/TinyStoriesV2-GPT4-train.bin" \
    --val-data "$LB_DATA/TinyStoriesV2-GPT4-valid.bin" \
    --scratch-root "$LB_SCRATCH" \
    --attention-impl "$CHOICE_ATTN" --compile "$CHOICE_COMPILE" \
    --record true --max-steps 30 --stop-after-steps 29 \
    --checkpoint-interval 20 --accum-interval 0 \
    --eval-interval 1000000 --final-full-eval false \
    || abort "preflight recorded run failed"
python cluster/check_snapshot.py "$PRE_OUT" --row 2 --step 20 \
    || abort "snapshot row 2 (step 20) does not match the checkpoint bitwise"
rm -rf "${PRE_OUT:?}"
echo "snapshot writer OK on GPU"

# ------------------------------------------------------------------ pilot
echo "=== pilot: run_id=pilot_i0_d0 -> $PILOT_DIR ==="
t0=$SECONDS
python -m lb.train --config configs/pilot.json --run-dir "$PILOT_DIR" \
    --run-id pilot_i0_d0 \
    --train-data "$LB_DATA/TinyStoriesV2-GPT4-train.bin" \
    --val-data "$LB_DATA/TinyStoriesV2-GPT4-valid.bin" \
    --runs-root "$LB_RUNS" --scratch-root "$LB_SCRATCH" \
    --attention-impl "$CHOICE_ATTN" --compile "$CHOICE_COMPILE" \
    --record true
pilot_rc=$?
elapsed=$((SECONDS - t0))

# ------------------------------------------------------------------ epilogue
echo "=== epilogue ==="
echo "pilot exit code      $pilot_rc"
printf 'pilot wall time      %d s = %.2f h\n' "$elapsed" "$(awk -v e="$elapsed" 'BEGIN{printf "%.4f", e/3600}')"
echo "--- summary.json ---"
cat "$PILOT_DIR/summary.json" 2>/dev/null || echo "(no summary.json)"
echo "--- final validation loss (full validation set) ---"
python - "$PILOT_DIR" <<'PY' || true
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
s = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
print("val_loss_full  ", s.get("val_loss_full", "MISSING"))
print("val_loss_fixed ", s.get("val_loss_fixed", "MISSING"))
print("induction      ", s.get("induction_score", "MISSING"))
print("steps          ", s.get("steps", "MISSING"))
print("diverged       ", s.get("diverged", "MISSING"))
PY
echo "--- du ---"
du -sh "$PILOT_DIR" 2>/dev/null
echo "--- quota (after) ---"
quota 2>&1 | head -12
echo "=== done at $(date -Is) ==="
exit "$pilot_rc"
