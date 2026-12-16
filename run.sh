#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
for lib in "$site"/nvidia/*/lib; do export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; done
export PATH="$site/nvidia/cuda_nvcc/bin:$PATH"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$site/nvidia/cuda_nvcc --xla_gpu_exclude_nondeterministic_ops=true --xla_gpu_autotune_level=0"
export PYTHONDONTWRITEBYTECODE=1
case "${1:-}" in
  train)
    mkdir -p main/{inputs,deployments,diagnostics}
    for seed in 0 1; do
      python main/code/pilot2.py prepare --seed "$seed"
      python main/code/pilot2.py train --seed "$seed"
    done
    python main/code/worker.py prepare
    python main/code/worker.py train --seed 2 --role baseline --epochs 100
    for seed in 0 1 2; do
      python main/code/worker.py deploy_baseline --seed "$seed"
      for epochs in 5 10 20; do
        for role in ordinary qat; do
          python main/code/worker.py train --seed "$seed" --role "$role" --epochs "$epochs"
        done
        python main/code/worker.py deploy_extra --seed "$seed" --epochs "$epochs"
      done
    done
    python main/code/catalogue.py
    python main/code/statistics.py
    python main/code/diagnostics.py
    ;;
  calibration)
    mkdir -p main/calibration/{inputs,results}
    python main/code/calibration_inputs.py
    for seed in 0 1 2; do
      for role in A C; do
        python main/code/calibration_worker.py --seed "$seed" --role "$role" --conditions random_n128 random_n256 random_n512 random_n1024 random_n2048 balanced_n512
      done
    done
    python main/code/calibration_statistics.py
    ;;
  test)
    python main/test/code/official_test.py
    python main/test/code/paired_statistics.py
    ;;
  kernels)
    export OPENBLAS_NUM_THREADS=1
    export KERNEL=builtin
    mkdir -p analysis/{builtin,xnn}/{results,outputs}
    mkdir analysis/builtin/inputs
    python analysis/code/collect.py smoke
    python analysis/code/collect.py collect
    python analysis/code/collect.py qat
    python analysis/code/kernel_audit.py
    for KERNEL in builtin xnn; do
      if [[ $KERNEL == xnn ]]; then
        cp -r analysis/builtin/inputs analysis/xnn/
        cp -r analysis/builtin/outputs/s?_QAT_fake analysis/xnn/outputs/
        cp analysis/collection_method.json analysis/xnn/inputs/
        for mode in historical probe collect; do python analysis/code/xnn_collect.py "$mode"; done
      fi
      for step in stage1 stage2 stage3 supplement replay_margin_audit; do python "analysis/code/$step.py"; done
    done
    python analysis/code/batch_audit.py
    python analysis/code/compare.py
    ;;
  *) echo 'bash run.sh {train|calibration|test|kernels}' >&2; exit 2 ;;
esac
