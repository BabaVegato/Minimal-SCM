# Scaled-CNN Gaussian-Ring SCM Reproduction

This directory is a standalone minimal version of the latest scaled-CNN SCM
experiment path. It is independent of the larger repository and keeps only:

- CIFAR-100 and ImageNet-100 data loading,
- the `scaled_cnn` architecture,
- Gaussian ring module memberships with fixed centers and learnable widths,
- top-1 SCM routing,
- the modularity loss `cross_entropy + alpha * (H_sample - H_batch)`,
- dense and sparse top-1 evaluation,
- Figure-4-style training-evolution plots for accuracy, class-module MI, and
  effective module count.

It does not include the old sweep machinery, baseline clustering, ResNet,
learned-router controls, or broad analysis scripts.

## Overview

![Gaussian ring module specialization](assets/learned_fc2fc3_mod4_seed42_fc2_start_end_paper.png)

![SCM overview diagram](assets/overview_diagram_scm.png)

## Install

Python 3.9+ is recommended.

```bash
cd SCM
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Latest Default Recipe

The command-line defaults match the current scaled-CNN Gaussian-ring SCM recipe:

| Setting | Value |
| --- | --- |
| Architecture | `scaled_cnn` |
| Routed layer | `fc2` |
| Modules | `4` |
| Hidden width | `512` |
| Epochs | `150` |
| Batch size | `128` |
| Optimizer | Adam |
| Learning rate | `1e-3` |
| Routing temperature / gamma | fixed at `0.3` in `scm/model.py` |
| Routing loss weight / alpha | `0.1` |
| Gaussian topology | fixed-center ring |
| Gaussian sigma budget factor | `1.25` |
| Train forward path | top-1 sparse |
| Eval modes | dense, sparse top-1 |

## CIFAR-100

```bash
python -m scm.train \
  --dataset cifar100 \
  --data-root ./data \
  --download \
  --output-dir runs/cifar100_fc2_scaledcnn_scm
```

If your CIFAR-100 folder already exists, `--data-root` can point either to the
directory that contains `cifar-100-python` or to `cifar-100-python` itself.

### G5K Launcher

A simple OAR launcher is provided for re-running the CIFAR-100 reproduction:

```bash
cd SCM
mkdir -p OAR
oarsub -S ./scripts/run_cifar100_g5k.sh
```

Useful overrides:

```bash
# One-epoch smoke run.
EPOCHS=1 BATCH_SIZE=16 NUM_WORKERS=0 EVAL_EVERY_EPOCHS=1 \
  PROJECT_NAME=scm_cifar100_smoke \
  oarsub -S ./scripts/run_cifar100_g5k.sh

# Full run with a different seed.
SEED=43 PROJECT_NAME=scm_cifar100_seed43 \
  oarsub -S ./scripts/run_cifar100_g5k.sh

# Dense-trained control for overlaying with the default top-1-trained run.
DENSE_TRAINING=1 PROJECT_NAME=scm_cifar100_dense_control \
  oarsub -S ./scripts/run_cifar100_g5k.sh
```

The launcher defaults to the G5K dataset root used in the original scripts:
`/srv/storage/taran@storage2.rennes.grid5000.fr/DeepLearning/datasets`. Set
`CIFAR100_ROOT=/path/to/datasets` if needed.

After training, the launcher also writes:

- `figures/figure4_training_evolution.png`,
- `figures/figure4_training_evolution.pdf`,
- `figures/figure4_training_evolution.svg`,
- `figures/figure4_training_evolution.csv`.

Set `MAKE_FIGURES=0` to skip this plotting step.

## ImageNet-100

The fixed CMC ImageNet-100 synset list is bundled in
`scm/imagenet100_cmc_synsets.txt`.

```bash
python -m scm.train \
  --dataset imagenet100 \
  --data-root /path/to/ImageNet \
  --imagenet100-split cmc \
  --output-dir runs/imagenet100_cmc_fc2_scaledcnn_scm
```

The ImageNet root may use either:

- `/path/to/ImageNet/train` and `/path/to/ImageNet/val`, or
- `/path/to/ImageNet/ILSVRC/Data/CLS-LOC/train` and `val`.

## Useful Variants

Route `fc2` and `fc3`:

```bash
python -m scm.train \
  --dataset imagenet100 \
  --data-root /path/to/ImageNet \
  --routing-layers fc2 fc3 \
  --output-dir runs/imagenet100_fc2_fc3_scaledcnn_scm
```

Use 8 modules:

```bash
python -m scm.train \
  --dataset cifar100 \
  --data-root ./data \
  --num-modules 8 \
  --output-dir runs/cifar100_fc2_k8_scaledcnn_scm
```

Run a short smoke training pass:

```bash
python -m scm.train \
  --dataset cifar100 \
  --data-root ./data \
  --download \
  --epochs 1 \
  --batch-size 16 \
  --num-workers 0 \
  --eval-every-epochs 1 \
  --output-dir runs/smoke
```

## Figure 4-Style Training Curves

Each eval epoch logs dense/sparse accuracy plus routing diagnostics for the
active layer: `I(Y;M)` in bits, module entropy, effective module count, and
winner histograms. To regenerate the paper-style training-evolution plot from
one run:

```bash
python -m scm.figures \
  --run-dirs runs/cifar100_fc2_scaledcnn_scm \
  --output-dir runs/cifar100_fc2_scaledcnn_scm/figures
```

To overlay a dense-trained control and the default top-1-trained SCM run:

```bash
python -m scm.figures \
  --run-dirs runs/dense_control runs/top1_scm \
  --labels "Dense-trained SCM" "Top-1-trained SCM" \
  --output-dir runs/figure4_check
```

## Outputs

Each run writes:

- `scaledcnn_scm.pt`: model checkpoint,
- `results.json`: arguments, per-epoch metrics, final dense/sparse accuracies,
- `figures/figure4_training_evolution.*`: Figure-4-style check plot if produced,
- `class_mapping.json`: class-name to class-index mapping.
