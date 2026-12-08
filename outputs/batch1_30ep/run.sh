#!/usr/bin/env bash
set -uo pipefail

out_root=outputs/batch1_30ep
data_dir=./data/intel
python_bin=/data/miniconda/envs/torch/bin/python
experiment_configs=configs/CNN_Intel6_8_Accuracy_Experiments
export CUDA_VISIBLE_DEVICES=0
export MPLBACKEND=Agg

declare -a experiment_dirs=()
declare -a pids=()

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

start_run cnn-swish 44 configs/custom_cnn_swish.json
start_run E04_Deep 43 "$experiment_configs/E04_MiniResNet_Deep.yaml"
start_run E04_Deep 44 "$experiment_configs/E04_MiniResNet_Deep.yaml"
start_run E05_Wide 43 "$experiment_configs/E05_MiniResNet_Wide.yaml"
start_run E05_Wide 44 "$experiment_configs/E05_MiniResNet_Wide.yaml"
start_run E06_Stage3 43 "$experiment_configs/E06_MiniResNet_Stage3.yaml"
start_run E06_Stage3 44 "$experiment_configs/E06_MiniResNet_Stage3.yaml"
start_run resnet-relu 42 configs/mini_resnet_intel_relu.yaml

exec > >(tee "$out_root/batch.log") 2>&1
echo "已启动 ${#pids[@]} 组实验，等待完成。"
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
