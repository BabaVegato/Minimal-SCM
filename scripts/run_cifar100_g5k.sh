#!/bin/bash
set -euo pipefail

#OAR -n SCM_CIFAR100_fc2
#OAR -q abaca
#OAR -l /nodes=1/gpu=1,walltime=2:00:00
#OAR -p gpu_mem >= 24000 AND gpu_model != 'Quadro P6000'
#OAR -O OAR/OAR%jobid%.out
#OAR -E OAR/OAR%jobid%.err

export PYTHONUNBUFFERED=1

die() {
    echo "[ERROR] $*" >&2
    exit 1
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCM_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PROJECT_NAME="${PROJECT_NAME:-scm_cifar100_scaledcnn_repro}"
STORAGE_BASE="${STORAGE_BASE:-/srv/storage/taran@storage2.rennes.grid5000.fr/brossign/modularity_storage}"
STORAGE_ROOT="$STORAGE_BASE/$PROJECT_NAME"
RESULTS_ROOT="$STORAGE_ROOT/results"

VENV_PATH="${VENV_PATH:-$HOME/envs/modularity}"
PYTHON_BIN="${PYTHON_BIN:-}"

CIFAR100_BASE_FOLDER="cifar-100-python"
CIFAR100_ROOT="${CIFAR100_ROOT:-/srv/storage/taran@storage2.rennes.grid5000.fr/DeepLearning/datasets}"
CIFAR100_ROOT="${CIFAR100_ROOT%/}"
DOWNLOAD="${DOWNLOAD:-0}"

SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-150}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-4}"
HIDDEN="${HIDDEN:-512}"
LR="${LR:-1e-3}"
DEVICE="${DEVICE:-auto}"

NUM_MODULES="${NUM_MODULES:-4}"
ROUTING_LAYERS="${ROUTING_LAYERS:-fc2}"
ALPHA="${ALPHA:-0.1}"
GAMMA="${GAMMA:-0.3}"
GAUSSIAN_TEMP="${GAUSSIAN_TEMP:-1.0}"
GAUSSIAN_BUDGET_FACTOR="${GAUSSIAN_BUDGET_FACTOR:-1.25}"
GAUSSIAN_WIDTH_TEMP="${GAUSSIAN_WIDTH_TEMP:-1.0}"
EVAL_EVERY_EPOCHS="${EVAL_EVERY_EPOCHS:-10}"
DENSE_TRAINING="${DENSE_TRAINING:-0}"
MAKE_FIGURES="${MAKE_FIGURES:-1}"
RESUME_IF_DONE="${RESUME_IF_DONE:-1}"

resolve_python() {
    if [ -n "$PYTHON_BIN" ]; then
        echo "$PYTHON_BIN"
        return
    fi
    if [ -x "$VENV_PATH/bin/python" ]; then
        echo "$VENV_PATH/bin/python"
        return
    fi
    if [ -x "$SCM_ROOT/.venv/bin/python" ]; then
        echo "$SCM_ROOT/.venv/bin/python"
        return
    fi
    echo "python"
}

resolve_cifar_root() {
    if [ "$DOWNLOAD" -eq 1 ]; then
        echo "$CIFAR100_ROOT"
        return
    fi
    if [ -d "$CIFAR100_ROOT/$CIFAR100_BASE_FOLDER" ]; then
        echo "$CIFAR100_ROOT"
        return
    fi
    if [ "${CIFAR100_ROOT##*/}" = "$CIFAR100_BASE_FOLDER" ] && [ -d "$CIFAR100_ROOT" ]; then
        dirname "$CIFAR100_ROOT"
        return
    fi
    die "Could not find cifar-100-python under CIFAR100_ROOT=$CIFAR100_ROOT. Set DOWNLOAD=1 to let torchvision download it."
}

mkdir -p "$RESULTS_ROOT"
PYTHON="$(resolve_python)"
DATA_ROOT="$(resolve_cifar_root)"
read -r -a ROUTING_LAYER_ARGS <<< "$ROUTING_LAYERS"

LAYER_TAG="${ROUTING_LAYERS// /-}"
TRAIN_TAG="trainTop1"
if [ "$DENSE_TRAINING" -eq 1 ]; then
    TRAIN_TAG="trainDense"
fi
GAUSS_TAG="gmod_ring_gt${GAUSSIAN_TEMP}_gbf${GAUSSIAN_BUDGET_FACTOR}_gwt${GAUSSIAN_WIDTH_TEMP}"
RUN_NAME="softmoe_top1_${TRAIN_TAG}_${GAUSS_TAG}_a${ALPHA}_g${GAMMA}_${LAYER_TAG}_scaled_cnn_seed${SEED}_bs${BATCH_SIZE}_ep${EPOCHS}_mod${NUM_MODULES}"
RUN_DIR="$RESULTS_ROOT/$RUN_NAME"

if [ "$RESUME_IF_DONE" -eq 1 ] && [ -f "$RUN_DIR/results.json" ]; then
    echo "[SKIP] Existing results found: $RUN_DIR/results.json"
    if [ "$MAKE_FIGURES" -eq 1 ]; then
        cd "$SCM_ROOT"
        "$PYTHON" -m scm.figures \
            --run-dirs "$RUN_DIR" \
            --output-dir "$RUN_DIR/figures" \
            --layer "${ROUTING_LAYER_ARGS[0]}"
    fi
    exit 0
fi

ARGS=(
    -m scm.train
    --dataset cifar100
    --data-root "$DATA_ROOT"
    --seed "$SEED"
    --epochs "$EPOCHS"
    --batch-size "$BATCH_SIZE"
    --num-workers "$NUM_WORKERS"
    --hidden "$HIDDEN"
    --lr "$LR"
    --device "$DEVICE"
    --output-dir "$RUN_DIR"
    --num-modules "$NUM_MODULES"
    --routing-layers "${ROUTING_LAYER_ARGS[@]}"
    --alpha "$ALPHA"
    --gamma "$GAMMA"
    --gaussian-temperature "$GAUSSIAN_TEMP"
    --gaussian-sigma-budget-factor "$GAUSSIAN_BUDGET_FACTOR"
    --gaussian-width-temperature "$GAUSSIAN_WIDTH_TEMP"
    --eval-every-epochs "$EVAL_EVERY_EPOCHS"
    --eval-modes dense sparse_top1
)

if [ "$DOWNLOAD" -eq 1 ]; then
    ARGS+=(--download)
fi
if [ "$DENSE_TRAINING" -eq 1 ]; then
    ARGS+=(--dense-training)
fi

cd "$SCM_ROOT"

echo "============================================================"
echo "Standalone SCM CIFAR-100 scaled_cnn reproduction"
echo "Started: $(date)"
echo "Host: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "SCM root: $SCM_ROOT"
echo "Python: $PYTHON"
echo "Project: $PROJECT_NAME"
echo "Data root: $DATA_ROOT"
echo "Run: $RUN_NAME"
echo "Results: $RUN_DIR"
echo "Epochs/batch/lr: $EPOCHS / $BATCH_SIZE / $LR"
echo "Seed: $SEED"
echo "Routing layers: ${ROUTING_LAYER_ARGS[*]}"
echo "Modules: $NUM_MODULES"
echo "Alpha/gamma: $ALPHA / $GAMMA"
echo "Gaussian: T=$GAUSSIAN_TEMP budget=$GAUSSIAN_BUDGET_FACTOR width_T=$GAUSSIAN_WIDTH_TEMP"
echo "Train path: $TRAIN_TAG"
echo "============================================================"

"$PYTHON" "${ARGS[@]}"

if [ "$MAKE_FIGURES" -eq 1 ]; then
    "$PYTHON" -m scm.figures \
        --run-dirs "$RUN_DIR" \
        --output-dir "$RUN_DIR/figures" \
        --layer "${ROUTING_LAYER_ARGS[0]}"
fi

echo
echo "============================================================"
echo "Completed: $(date)"
echo "Results JSON: $RUN_DIR/results.json"
echo "Checkpoint: $RUN_DIR/scaledcnn_scm.pt"
if [ "$MAKE_FIGURES" -eq 1 ]; then
    echo "Figure 4-style plot: $RUN_DIR/figures/figure4_training_evolution.png"
fi
echo "============================================================"
