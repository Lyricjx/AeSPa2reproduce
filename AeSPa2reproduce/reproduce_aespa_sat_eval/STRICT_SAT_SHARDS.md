# Strict SAT-data comparison (fastMRI knee tiny)

The two engines below both read **the actual SAT `FastMRIMC` dataset** and use
SAT's mask, RSS target, crop, 3D maxval, and five metrics. Only reconstruction
differs: `senior` calls this copy's senior AeSPa implementation;
`sat` calls SAT's integrated `AeSPaRecon` and its bridge. The script requires
the SAT bridge's three senior-aligned operations (`upstream`). It never runs
the older `run_sat_benchmark_shard.py`/`MRIDataset` evaluation route.

Before running, copy `run_strict_sat_shard.py` and `merge_strict_sat_shards.py`
to `/data0/chenjunxian/reproduce_aespa_sat_eval`. Keep the existing aligned
SAT checkout and config; do not replace the senior source folder. Use an
output root that has never held benchmark results.

```bash
conda activate aespa
cd /data0/chenjunxian/reproduce_aespa_sat_eval
SAT_ROOT=/data0/chenjunxian/SAT
SAT_CONFIG="$SAT_ROOT/configs/test_bench_aespa.yaml"
SENIOR_OUT=/data0/chenjunxian/model_export/aespa_senior_sat_strict_knee_20261021
SAT_OUT=/data0/chenjunxian/model_export/aespa_bridge_sat_strict_knee_20261021

# One paired slice first. Each command may take several minutes.
CUDA_VISIBLE_DEVICES=5 python -u run_strict_sat_shard.py \
  --engine senior --config conf/AeSPa_fastmri_knee.yaml \
  --sat-root "$SAT_ROOT" --sat-config "$SAT_CONFIG" \
  --shard-index 0 --num-shards 4 --max-slices 1 --output-root "$SENIOR_OUT"
CUDA_VISIBLE_DEVICES=5 python -u run_strict_sat_shard.py \
  --engine sat --config conf/AeSPa_fastmri_knee.yaml \
  --sat-root "$SAT_ROOT" --sat-config "$SAT_CONFIG" \
  --shard-index 0 --num-shards 4 --max-slices 1 --output-root "$SAT_OUT"
python compare_sat_slice_metrics.py \
  --reference "$SAT_OUT/shard_00/slice_metrics.csv" \
  --candidate "$SENIOR_OUT/shard_00/slice_metrics.csv"
```

The one-slice difference is a diagnostic only: two seeded runs were observed
to vary by more than 1 dB. Do not accept/reject model parity from this pilot.
If the preflight, identity check, or protocol check fails, stop before the
full run. Use `nvidia-smi` to verify physical GPUs 4–7 are free.

Run the complete senior evaluation first. Shard 0 resumes after the pilot.
Do not edit the code or configs while a run is in progress; the per-shard
manifest prevents mixing changed files on resume.

```bash
for shard in 0 1 2 3; do
  gpu=$((shard + 4))
  CUDA_VISIBLE_DEVICES="$gpu" nohup python -u run_strict_sat_shard.py \
    --engine senior --config conf/AeSPa_fastmri_knee.yaml \
    --sat-root "$SAT_ROOT" --sat-config "$SAT_CONFIG" \
    --shard-index "$shard" --num-shards 4 --output-root "$SENIOR_OUT" \
    > "strict_senior_shard${shard}_gpu${gpu}.log" 2>&1 &
done
wait
python merge_strict_sat_shards.py \
  --output-root "$SENIOR_OUT" --num-shards 4 --expected-slices 559
```

After the senior jobs are finished and GPUs are free, run integrated SAT:

```bash
for shard in 0 1 2 3; do
  gpu=$((shard + 4))
  CUDA_VISIBLE_DEVICES="$gpu" nohup python -u run_strict_sat_shard.py \
    --engine sat --config conf/AeSPa_fastmri_knee.yaml \
    --sat-root "$SAT_ROOT" --sat-config "$SAT_CONFIG" \
    --shard-index "$shard" --num-shards 4 --output-root "$SAT_OUT" \
    > "strict_sat_shard${shard}_gpu${gpu}.log" 2>&1 &
done
wait
python merge_strict_sat_shards.py \
  --output-root "$SAT_OUT" --num-shards 4 --expected-slices 559
python compare_sat_slice_metrics.py \
  --reference "$SAT_OUT/slice_metrics.csv" \
  --candidate "$SENIOR_OUT/slice_metrics.csv"
```

Each merged root contains per-slice, per-volume, and mean/std CSVs. The
comparer reports `senior - SAT` deltas on the same slice IDs. Full 559-slice
GPU evaluation has **not** been run locally; inspect logs and exit status on
the server before trusting the merge. The merge refuses missing or duplicate
slices, a wrong shard assignment, mixed configs/code, or a wrong data/model
protocol. It refuses to overwrite an already merged root.
