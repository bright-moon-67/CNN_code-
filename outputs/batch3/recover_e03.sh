#!/usr/bin/env bash
set -euo pipefail

out_root=outputs/batch3
exec > >(tee "$out_root/recover_e03.log") 2>&1

echo "等待两组 E02 释放 GPU 显存。"
while :; do
  completed=0
  failed=0
  for seed in 43 44; do
    log="$out_root/E02_Res128/seed-$seed/train.log"
    if grep -q '^exit_code=0 ' "$log"; then
      ((completed += 1))
    elif grep -q '^exit_code=' "$log"; then
      failed=1
    fi
  done
  if (( completed == 2 )); then
    break
  fi
  if (( failed )); then
    echo "E02 中有重试失败，取消 E03 自动重跑。"
    exit 1
  fi
  sleep 30
done

run_dir="$out_root/E03_Epoch60/seed-44"
grep -q '^exit_code=1 ' "$run_dir/train.log"
test ! -e "$run_dir/train.failed.log"
mv "$run_dir/train.log" "$run_dir/train.failed.log"

status=0
/data/miniconda/envs/torch/bin/python -u train.py   --data_dir ./data/intel   --config configs/CNN_Intel6_8_Accuracy_Experiments/E03_MiniResNet_Epoch60.yaml   --device gpu --seed 44 --out_dir "$run_dir" > "$run_dir/train.log" 2>&1 || status=$?
echo "group=E03_Epoch60 seed=44 rerun_exit_code=$status end=$(date -Iseconds)"
printf 'exit_code=%s end=%s
' "$status" "$(date -Iseconds)" >> "$run_dir/train.log"

batch_status=$status
for log in "$out_root"/*/*/train.log; do
  if ! grep -q '^exit_code=0 ' "$log"; then
    batch_status=1
  fi
done
grep -H '最优测试集准确率' "$out_root"/*/*/train.log || true
echo "batch_exit_code=$batch_status end=$(date -Iseconds)"
exit "$batch_status"
