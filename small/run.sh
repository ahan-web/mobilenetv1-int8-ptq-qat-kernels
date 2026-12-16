#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
for lib in "$site"/nvidia/*/lib; do export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; done
export PATH="$site/nvidia/cuda_nvcc/bin:$PATH"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$site/nvidia/cuda_nvcc"
export PYTHONDONTWRITEBYTECODE=1
case "${1:-}" in
  pilot)
    mkdir -p inputs preflight
    python implementation/pilot.py prepare
    for variant in S1 S2; do
      for task in smoke train deploy; do
        python implementation/pilot.py "$task" --variant "$variant"
      done
    done
    ;;
  train)
    python implementation/stage1_worker.py --mode stage1 --out stage1 --task prepare
    for seed in 0 1 2; do
      for task in baseline ordinary qat deploy; do
        python implementation/stage1_worker.py --mode stage1 --out stage1 --seed "$seed" --task "$task"
      done
    done
    protocol=$(sha256sum stage3/spec/validation_protocol.json | cut -d' ' -f1)
    python stage3/code/worker.py --protocol-sha "$protocol" --task prepare
    for seed in 0 1 2; do
      for epochs in 5 20; do
        for role in ordinary qat; do
          python stage3/code/worker.py --protocol-sha "$protocol" --task train --seed "$seed" --epochs "$epochs" --role "$role"
        done
        python stage3/code/worker.py --protocol-sha "$protocol" --task deploy --seed "$seed" --epochs "$epochs"
      done
      python stage3/code/worker.py --protocol-sha "$protocol" --task calibration --seed "$seed"
    done
    python stage3/code/catalogue.py
    python stage3/code/statistical_analysis.py --split validation
    python stage3/code/freeze_test.py
    ;;
  test)
    python stage3/code/official_test.py
    python stage3/code/statistical_analysis.py --split test
    ;;
  *) echo 'bash small/run.sh {pilot|train|test}' >&2; exit 2 ;;
esac
