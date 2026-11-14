# 师兄仓库：两个完整测试集

本目录独立运行师兄的 `reproduce_aespa`，不依赖 SAT，也不使用 SAT 中的
`aespa_bridge`、测试配置或评价函数。本次只测试两个完整数据集，不再运行单切片流程。

上游仓库：<https://github.com/zj-zhan/reproduce_aespa>

固定 commit：`11dfeec552856f0c93126a436e2d5908a15b553b`

`reconv1.py`、模型、mask、数据预处理和评价代码均保持该 commit 原样。新增脚本只负责
检查数据、将完整数据集分给多个独立 GPU 进程，以及按上游相同的 `np.mean/np.std`
合并结果。

## 1. 数据配置

fastMRI knee：

```text
conf/AeSPa_fastmri_knee.yaml
/data0/zijian/data/testdataset_tiny/fastmri_knee_mc_tiny/multicoil_val1
```

Stanford2D：

```text
conf/AeSPa_stanford2d.yaml
/data0/zijian/data/testdataset_tiny/stanford2d_tiny/test
```

## 2. 上传后先检查两个数据集

```bash
conda activate aespa
cd /data0/chenjunxian/reproduce_aespa_upstream

python check_full_dataset.py --config conf/AeSPa_fastmri_knee.yaml
python check_full_dataset.py --config conf/AeSPa_stanford2d.yaml
```

分别记录输出中的 `Total slices`。如果路径不存在，先用下面的命令查看实际目录层级，再只
修改对应 YAML 的 `data_path`：

```bash
find /data0/zijian/data/testdataset_tiny/fastmri_knee_mc_tiny -maxdepth 2 -type f -name '*.h5' | head
find /data0/zijian/data/testdataset_tiny/stanford2d_tiny -maxdepth 2 -type f -name '*.h5' | head
```

## 3. 四卡运行 fastMRI knee

先用 `nvidia-smi` 确认物理 GPU 4、5、6、7 可用。每个进程只暴露一张卡，因此配置中的
逻辑设备固定为 `cuda:0`。

```bash
KNEE_OUT=/data0/chenjunxian/model_export/aespa_fastmri_knee_repo_11dfeec

CUDA_VISIBLE_DEVICES=4 nohup python -u run_full_benchmark_shard.py --config conf/AeSPa_fastmri_knee.yaml --shard-index 0 --num-shards 4 --output-root "$KNEE_OUT" > knee_shard0_gpu4.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 nohup python -u run_full_benchmark_shard.py --config conf/AeSPa_fastmri_knee.yaml --shard-index 1 --num-shards 4 --output-root "$KNEE_OUT" > knee_shard1_gpu5.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 nohup python -u run_full_benchmark_shard.py --config conf/AeSPa_fastmri_knee.yaml --shard-index 2 --num-shards 4 --output-root "$KNEE_OUT" > knee_shard2_gpu6.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 nohup python -u run_full_benchmark_shard.py --config conf/AeSPa_fastmri_knee.yaml --shard-index 3 --num-shards 4 --output-root "$KNEE_OUT" > knee_shard3_gpu7.log 2>&1 &
```

脚本支持断点续跑；重复完全相同的命令会跳过已经写入 shard CSV 的切片。

四个进程全部结束后合并，其中 `<KNEE_TOTAL>` 替换为检查脚本打印的切片数：

```bash
python merge_full_benchmark_shards.py \
  --output-root "$KNEE_OUT" \
  --num-shards 4 \
  --expected-slices <KNEE_TOTAL>
```

## 4. 四卡运行 Stanford2D

等 knee 四个进程结束、GPU 释放后，再运行 Stanford2D：

```bash
STANFORD_OUT=/data0/chenjunxian/model_export/aespa_stanford2d_repo_11dfeec

CUDA_VISIBLE_DEVICES=4 nohup python -u run_full_benchmark_shard.py --config conf/AeSPa_stanford2d.yaml --shard-index 0 --num-shards 4 --output-root "$STANFORD_OUT" > stanford2d_shard0_gpu4.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 nohup python -u run_full_benchmark_shard.py --config conf/AeSPa_stanford2d.yaml --shard-index 1 --num-shards 4 --output-root "$STANFORD_OUT" > stanford2d_shard1_gpu5.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 nohup python -u run_full_benchmark_shard.py --config conf/AeSPa_stanford2d.yaml --shard-index 2 --num-shards 4 --output-root "$STANFORD_OUT" > stanford2d_shard2_gpu6.log 2>&1 &
CUDA_VISIBLE_DEVICES=7 nohup python -u run_full_benchmark_shard.py --config conf/AeSPa_stanford2d.yaml --shard-index 3 --num-shards 4 --output-root "$STANFORD_OUT" > stanford2d_shard3_gpu7.log 2>&1 &
```

全部结束后合并：

```bash
python merge_full_benchmark_shards.py \
  --output-root "$STANFORD_OUT" \
  --num-shards 4 \
  --expected-slices <STANFORD_TOTAL>
```

## 5. 正式结果

与师兄表格比较的是两个合并文件中的 `Average` 和 `Std`：

```text
/data0/chenjunxian/model_export/aespa_fastmri_knee_repo_11dfeec/eval_metrics.csv
/data0/chenjunxian/model_export/aespa_stanford2d_repo_11dfeec/eval_metrics.csv
```

不要把单个 shard 的 CSV 或单个切片指标与表格的 `mean ± std` 比较。
