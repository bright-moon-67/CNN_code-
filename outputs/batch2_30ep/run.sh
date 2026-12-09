#!/usr/bin/env bash
# 第 2 批：ReLU 补种子(43/44) + Shallow + Narrow，共 8 组
set -uo pipefail

cd "$(dirname "$0")/../.."   # -> CNN_code 根目录

out_root=outputs/batch2_30ep
data_dir=./data/intel
python_bin=/data/miniconda/envs/torch/bin/python
export CUDA_VISIBLE_DEVICES=0
export MPLBACKEND=Agg

declare -a pids=()
declare -a experiment_dirs=()

start_run() {
  local group=$1 seed=$2 config=$3
  local run_dir="$out_root/$group/seed-$seed"
  mkdir -p "$run_dir" || return
  (
    echo "group=$group seed=$seed config=$config start=$(date -Iseconds)"
    "$python_bin" -u train.py --data_dir "$data_dir" --config "$config" --device gpu --seed "$seed" --out_dir "$run_dir"
    status=$?
    echo "exit_code=$status end=$(date -Iseconds)"
    exit "$status"
  ) > "$run_dir/train.log" 2>&1 &
  pids+=("$!")
  experiment_dirs+=("$run_dir")
}

mkdir -p "$out_root"
exec > >(tee "$out_root/batch.log") 2>&1

start_run resnet-relu    43 configs/mini_resnet_intel_relu.yaml
start_run resnet-relu    44 configs/mini_resnet_intel_relu.yaml
start_run resnet-shallow 42 configs/mini_resnet_intel_shallow.yaml
start_run resnet-shallow 43 configs/mini_resnet_intel_shallow.yaml
start_run resnet-shallow 44 configs/mini_resnet_intel_shallow.yaml
start_run resnet-narrow  42 configs/mini_resnet_intel_narrow.yaml
start_run resnet-narrow  43 configs/mini_resnet_intel_narrow.yaml
start_run resnet-narrow  44 configs/mini_resnet_intel_narrow.yaml

echo "已启动 ${#pids[@]} 组实验，等待完成... start=$(date -Iseconds)"
batch_status=0
for i in "${!pids[@]}"; do
  run_status=0
  wait "${pids[$i]}" || run_status=$?
  if (( run_status != 0 )); then
    batch_status=1
  fi
  echo "${experiment_dirs[$i]} exit_code=$run_status"
done
grep -H '最优测试集准确率' "$out_root"/*/*/train.log || true
echo "batch_exit_code=$batch_status end=$(date -Iseconds)"
exit "$batch_status"
