# Original AeSPa reconstruction, SAT knee evaluation

This folder is a copy of the successful upstream reproduction. The original
`reproduce_aespa_upstream` folder and its benchmark outputs are not changed.
By default, the runner calls the original `reconv1.reconstruct_step` training
code, then evaluates with the pictured SAT configuration: RSS target, 3D volume
maxval, no background mask, and `volume_max` input normalization. It does not
call the SAT AeSPa bridge or SAT reconstruction model. The optional
`--model-protocol sat` mode changes only three reconstruction operations to
match the local SAT bridge: polar initialization, polar coil combination, and
AKSM-TV on magnitude. The default remains the senior implementation.

The new SAT-protocol results must use a new output directory. The old
`run_full_benchmark_shard.py` and `merge_full_benchmark_shards.py` still produce
the upstream protocol and are not the entry points for this experiment.

## 1. Upload and validate

Copy this complete folder to `/data0/chenjunxian/reproduce_aespa_sat_eval`.
Then on the server:

```bash
conda activate aespa
cd /data0/chenjunxian/reproduce_aespa_sat_eval

python check_sat_data_alignment.py \
  --config conf/AeSPa_fastmri_knee.yaml \
  --sat-root /data0/chenjunxian/SAT \
  --sat-config /data0/chenjunxian/SAT/configs/test_bench_aespa.yaml
```

Do not launch the full benchmark unless the check succeeds. It verifies the
active SAT YAML, all slice identities, coil counts, the exact mask lines,
and actual k-space/RSS/maxval/shape tensors for one slice per volume. If a
volume exceeds 15 coils, it stops: SAT would select a random subset that the
original AeSPa dataset did not select.

## 2. Run on GPUs 3, 4, 5, 6

Check that these GPUs are free with `nvidia-smi`. Use a new output root:

```bash
OUT=/data0/chenjunxian/model_export/aespa_original_sat_metrics_knee

CUDA_VISIBLE_DEVICES=3 nohup python -u run_sat_benchmark_shard.py --config conf/AeSPa_fastmri_knee.yaml --shard-index 0 --num-shards 4 --output-root "$OUT" > sat_knee_shard0_gpu3.log 2>&1 &
CUDA_VISIBLE_DEVICES=4 nohup python -u run_sat_benchmark_shard.py --config conf/AeSPa_fastmri_knee.yaml --shard-index 1 --num-shards 4 --output-root "$OUT" > sat_knee_shard1_gpu4.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 nohup python -u run_sat_benchmark_shard.py --config conf/AeSPa_fastmri_knee.yaml --shard-index 2 --num-shards 4 --output-root "$OUT" > sat_knee_shard2_gpu5.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 nohup python -u run_sat_benchmark_shard.py --config conf/AeSPa_fastmri_knee.yaml --shard-index 3 --num-shards 4 --output-root "$OUT" > sat_knee_shard3_gpu6.log 2>&1 &
```

Each process sees one physical GPU as logical `cuda:0`. The runner can resume
completed slices from its own `slice_metrics.csv`. It will not reuse old
upstream results, because those CSVs contain different metrics.

## 3. Merge only after all four shards finish

```bash
python merge_sat_benchmark_shards.py --output-root "$OUT" --num-shards 4 --expected-slices 559
```

The merge validates exact 0..558 coverage and writes `slice_metrics.csv`
for paired slice comparison with SAT, plus `summary_metrics.csv` for
mean and standard deviation. If the preflight prints a slice count other
than 559, stop and investigate rather than changing `--expected-slices` blindly.

Passing the data/metric check does not guarantee that two independently
implemented AeSPa reconstructors produce identical images; any remaining
paired metric gap may come from the reconstruction implementation.

## 4. Diagnose the model implementation against SAT

First run the preflight in step 1 against the exact SAT checkout used for the
integrated benchmark. It prints `SAT bridge model operations: sat`, `upstream`,
or `mixed`. If it prints `upstream`, the default AeSPa model operations already
match these three bridge operations; continue or compare the default run in
steps 2-3. If it prints `mixed`, stop and inspect the bridge before running.

Only when it prints `sat`, use the optional mode below. The runner checks the
SAT bridge source again before using a GPU and refuses a mismatched mode. Use a
**new** output root so no old metrics are reused. Pilot one slice first:

```bash
cd /data0/chenjunxian/reproduce_aespa_sat_eval
conda activate aespa
OUT=/data0/chenjunxian/model_export/aespa_sat_model_match_knee
SAT_ROOT=/data0/chenjunxian/SAT

CUDA_VISIBLE_DEVICES=4 python -u run_sat_benchmark_shard.py \
  --config conf/AeSPa_fastmri_knee.yaml --shard-index 0 --num-shards 4 \
  --model-protocol sat --sat-root "$SAT_ROOT" --max-slices 1 \
  --output-root "$OUT"

python compare_sat_slice_metrics.py \
  --reference /data0/chenjunxian/model_export/aespa2sat_knee/addtestset0_fastmrimc-knee/slice_metrics.csv \
  --candidate "$OUT/shard_00/slice_metrics.csv"
```

Replace `--reference` with the actual integrated SAT `slice_metrics.csv` path.
The comparison pairs `slice_idx`, `volume_id`, and `slice_in_volume` and reports
signed mean and largest absolute difference for every SAT metric. An empty or
still-running SAT CSV is not a valid reference. If slice 0 is far apart, stop
and inspect the reconstruction before spending time on all 559 slices.

If the pilot is acceptable, continue in the **same new output root**. Shard 0
will resume past its completed pilot slice:

```bash
CUDA_VISIBLE_DEVICES=4 nohup python -u run_sat_benchmark_shard.py --config conf/AeSPa_fastmri_knee.yaml --shard-index 0 --num-shards 4 --model-protocol sat --sat-root "$SAT_ROOT" --output-root "$OUT" > sat_model_shard0_gpu4.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 nohup python -u run_sat_benchmark_shard.py --config conf/AeSPa_fastmri_knee.yaml --shard-index 1 --num-shards 4 --model-protocol sat --sat-root "$SAT_ROOT" --output-root "$OUT" > sat_model_shard1_gpu5.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 nohup python -u run_sat_benchmark_shard.py --config conf/AeSPa_fastmri_knee.yaml --shard-index 2 --num-shards 4 --model-protocol sat --sat-root "$SAT_ROOT" --output-root "$OUT" > sat_model_shard2_gpu6.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 nohup python -u run_sat_benchmark_shard.py --config conf/AeSPa_fastmri_knee.yaml --shard-index 3 --num-shards 4 --model-protocol sat --sat-root "$SAT_ROOT" --output-root "$OUT" > sat_model_shard3_gpu7.log 2>&1 &
```

After all four finish, merge and compare the complete paired data:

```bash
python merge_sat_benchmark_shards.py --output-root "$OUT" --num-shards 4 --expected-slices 559
python compare_sat_slice_metrics.py \
  --reference /data0/chenjunxian/model_export/aespa2sat_knee/addtestset0_fastmrimc-knee/slice_metrics.csv \
  --candidate "$OUT/slice_metrics.csv"
```

This experiment isolates the three known reconstruction-operation differences;
matching metrics would support integration parity, but would not by itself prove
bitwise equality of every intermediate tensor. The runner records the model
protocol per shard and the merge refuses mixed protocols.

## 5. Compare the completed pilot directly with integrated SAT

If the original integrated SAT `slice_metrics.csv` is unavailable, run exactly
one SAT slice using its own data loader, AeSPa adapter, bridge subprocess,
RSS target, crop, and metric functions. This requires no SAT repository edits.
Keep the copy's completed pilot CSV and use a new output directory:

```bash
cd /data0/chenjunxian/reproduce_aespa_sat_eval
conda activate aespa

CUDA_VISIBLE_DEVICES=4 python -u run_sat_reference_slice.py \
  --config conf/AeSPa_fastmri_knee.yaml \
  --sat-root /data0/chenjunxian/SAT \
  --sat-config /data0/chenjunxian/SAT/configs/test_bench_aespa.yaml \
  --slice-index 0 \
  --candidate-csv /data0/chenjunxian/model_export/aespa_sat_model_check_knee_20261021/shard_00/slice_metrics.csv \
  --output-dir /data0/chenjunxian/model_export/aespa_sat_reference_slice0_20261021
```

It verifies the SAT/AeSPa data alignment first, then writes the SAT reference
`slice_metrics.csv`, `target.npy`, and `reconstruction.npy`. The printed deltas
are candidate (AeSPa copy) minus SAT for the same slice. A mismatch after this
check points to the reconstruction path rather than unmatched source data or
evaluation settings. It does not identify which reconstruction operation differs.

## 6. SAT data and metrics with the senior AeSPa model

The `--model-protocol sat` pilot above is *not* the senior-model experiment.
For the requested comparison, use SAT's actual `FastMRIMC` slice, acquisition
mask, and GPU RSS target, but keep the senior model operations (`upstream`).
The new single-slice runner refuses an existing output directory:

```bash
cd /data0/chenjunxian/reproduce_aespa_sat_eval
conda activate aespa

CUDA_VISIBLE_DEVICES=5 python -u run_sat_senior_slice.py \
  --config conf/AeSPa_fastmri_knee.yaml \
  --sat-root /data0/chenjunxian/SAT \
  --sat-config /data0/chenjunxian/SAT/configs/test_bench_aespa.yaml \
  --slice-index 0 \
  --reference-csv /data0/chenjunxian/model_export/aespa_sat_reference_slice0_20261021/slice_metrics.csv \
  --output-dir /data0/chenjunxian/model_export/aespa_senior_sat_data_slice0_20261021
```

This output is a new senior-model result, not a continuation of the earlier
`model_protocol=sat` CSV. Its printed deltas are senior minus the existing SAT
bridge reference. The reference bridge currently uses SAT-model operations, so
those deltas measure the model difference; they are not yet a parity test of a
senior-aligned integrated SAT bridge. Both target and reconstruction arrays
are saved for a later pixel-level comparison.
