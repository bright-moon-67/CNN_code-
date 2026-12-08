#!/usr/bin/env bash
set -euo pipefail

out_root=outputs/batch3
config=configs/CNN_Intel6_8_Accuracy_Experiments/E02_MiniResNet_Res128.yaml
export CUDA_VISIBLE_DEVICES=0
export MPLBACKEND=Agg
exec > >(tee "$out_root/retry_e02.log") 2>&1

pids=()
for seed in 43 44; do
  run_dir="$out_root/E02_Res128/seed-$seed"
  grep -q '^exit_code=1 ' "$run_dir/train.log"
  test ! -e "$run_dir/train.initial.log"
  mv "$run_dir/train.log" "$run_dir/train.initial.log"
  (
    echo "group=E02_Res128 seed=$seed config=$config allocator=cuda_managed start=$(date -Iseconds)"
    status=0
    /data/miniconda/envs/torch/bin/python -u "$out_root/train_managed.py" --data_dir ./data/intel --config "$config" --device gpu --seed "$seed" --out_dir "$run_dir" || status=$?
    echo "exit_code=$status end=$(date -Iseconds)"
    exit "$status"
  ) > "$run_dir/train.log" 2>&1 &
  pids+=("$!")
done

echo "两组 E02 已使用 CUDA 统一内存重启。"
retry_status=0
for i in "${!pids[@]}"; do
  status=0
  wait "${pids[$i]}" || status=$?
  if (( status != 0 )); then
    retry_status=1
  fi
  echo "E02_Res128/seed-$((43 + i)) exit_code=$status"
done
echo "retry_exit_code=$retry_status end=$(date -Iseconds)"

while ! grep -q '^batch_exit_code=' "$out_root/batch.log"; do
  sleep 10
done

batch_status=0
for log in "$out_root"/*/*/train.log; do
  if ! grep -q '^exit_code=0 ' "$log"; then
    batch_status=1
  fi
done
grep -H '最优测试集准确率' "$out_root"/*/*/train.log || true
echo "batch_exit_code=$batch_status end=$(date -Iseconds)"
exit "$batch_status"
