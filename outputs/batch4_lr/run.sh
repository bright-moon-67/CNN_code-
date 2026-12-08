#!/usr/bin/env bash
set -uo pipefail

out_root=outputs/batch4_lr
data_dir=./data/intel
python_bin=/data/miniconda/envs/torch/bin/python
export CUDA_VISIBLE_DEVICES=0
export MPLBACKEND=Agg

declare -a run_dirs=()
declare -a pids=()

start_run() {
  local group=$1 seed=$2 config=$3
  local run_dir="$out_root/$group/seed-$seed"
  (
    echo "group=$group seed=$seed config=$config start=$(date -Iseconds)"
    "$python_bin" -u train.py --data_dir "$data_dir" --config "$config" --device gpu --seed "$seed" --out_dir "$run_dir"
    status=$?
    echo "exit_code=$status end=$(date -Iseconds)"
    exit "$status"
  ) > "$run_dir/train.log" 2>&1 &
  pids+=("$!")
  run_dirs+=("$run_dir")
}

start_run resnet-lr1e4 44 configs/mini_resnet_intel_lr1e4.yaml
start_run resnet-lr3e4 42 configs/mini_resnet_intel_lr3e4.yaml
start_run resnet-lr3e4 43 configs/mini_resnet_intel_lr3e4.yaml
start_run resnet-lr3e4 44 configs/mini_resnet_intel_lr3e4.yaml
start_run resnet-lr1e2 42 configs/mini_resnet_intel_lr1e2.yaml
start_run resnet-lr1e2 43 configs/mini_resnet_intel_lr1e2.yaml
start_run resnet-lr1e2 44 configs/mini_resnet_intel_lr1e2.yaml

exec > >(tee "$out_root/batch.log") 2>&1
echo "已启动 ${#pids[@]} 组学习率实验，等待完成。"
batch_status=0
for i in "${!pids[@]}"; do
  run_status=0
  wait "${pids[$i]}" || run_status=$?
  if (( run_status != 0 )); then
    batch_status=1
  fi
  echo "${run_dirs[$i]} exit_code=$run_status"
done
grep -H '最优测试集准确率' "$out_root"/*/*/train.log || true
echo "batch_exit_code=$batch_status end=$(date -Iseconds)"
exit "$batch_status"
