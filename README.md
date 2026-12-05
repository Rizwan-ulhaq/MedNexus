# MedNexus

MedNexus is a privacy-preserving, explainable multimodal deep learning
framework with a clinical decision support platform and a hospital
operations layer. It combines three data modalities — 12-lead ECG
signals, medical imaging (X-ray, CT, MRI and volumetric MRA), and
tabular patient records — through cross-modal attention fusion, and
presents model outputs to clinicians together with confidence estimates
and explanations. The system recommends; the clinician decides.

## Architecture

```
                ┌──────────────────┐
 ECG signal ───►│ CNN + GRU encoder │──┐
                │ (attention pool)  │  │
                └──────────────────┘  │   ┌─────────────────────┐
                                      ├──►│ Cross-modal attention│──► prediction
 Tabular ──────►│ MLP encoder       │──┘   │ fusion               │    + confidence
                └──────────────────┘      └─────────────────────┘    + explanation

 Imaging ─────► Hybrid CNN-Transformer encoder ──► prediction + Grad-CAM++ heatmap

 Training ────► Federated option: Flower clients train locally at each
                node; a FedAvg server aggregates weights only.
```

## Modules

**Operations platform** (`app/`) — Flask web application backed by
SQLite: patients, doctors and appointments management, role-based
dashboards for admin, doctor and reception users, and analysis pages
where trained models run on held-out records and images.

**ECG branch** (`mednexus/models/ecg_encoder.py`) — a convolutional
front-end feeds a GRU encoder with attention pooling. The encoder is
pretrained as an autoencoder (reconstruction objective) before
classifier training. The classification target is a set of five
diagnostic categories: Normal, Myocardial Infarction, ST/T Change,
Conduction Disturbance and Hypertrophy.

**Tabular branch** (`mednexus/models/fusion.py`) — an MLP over record
features: demographics plus per-lead signal statistics computed from
the recording itself.

**Fusion** — cross-modal attention, in which the tabular embedding
queries the ECG sequence features. Late fusion (probability averaging
of the two branch models) and single-modality variants are implemented
alongside for the ablation comparison.

**Imaging branch** (`mednexus/models/imaging.py`) — a hybrid
CNN-Transformer encoder: a convolutional stem tokenises the image or
volume, and a transformer encoder produces the classification. One
architecture serves planar X-ray, CT and MRI tasks and volumetric MRA
tasks. A ResNet-18 baseline (planar) and a compact CNN baseline
(volumetric) are trained on identical splits for comparison.

**Explainability** (`mednexus/explain/`) — SHAP values for the tabular
contribution to an assessment, Grad-CAM++ heatmaps for imaging, and
Monte Carlo Dropout confidence (mean probability and predictive
entropy over 30 stochastic forward passes) attached to every
prediction the platform shows.

**Federated training** (`mednexus/federated/`) — a Flower simulation
with three client nodes holding disjoint, label-skewed partitions of
the training records. Clients train locally and share weight updates
only; a FedAvg strategy aggregates them. The federated model is
evaluated on the same held-out test split as the centralised models.

## Evaluation

All results below are measured on held-out test splits with
patient-level separation between training and evaluation records.
Configurations are fixed (seed 42) and stored with the results under
`results/`. Classical baselines additionally report 3-fold
cross-validation on the training split.

### ECG and tabular (test n = 1200)

| Model | Accuracy | Macro F1 | Macro AUC |
|---|---|---|---|
| Logistic regression | 0.608 | 0.342 | 0.754 |
| Random forest | 0.607 | 0.324 | 0.775 |
| Tabular MLP | 0.616 | 0.325 | 0.767 |
| ECG only (CNN + GRU + attention) | 0.722 | 0.515 | 0.835 |
| Late fusion | 0.725 | 0.511 | 0.857 |
| Cross-attention fusion | **0.729** | **0.538** | 0.853 |

Cross-validation (3-fold, training split): logistic regression
0.606 ± 0.006 accuracy; random forest 0.618 ± 0.006.

### Imaging

| Task | Model | Accuracy | Macro F1 | Macro AUC | Test n |
|---|---|---|---|---|---|
| Chest X-ray | Hybrid CNN-Transformer | 0.824 | 0.787 | 0.951 | 624 |
| Chest X-ray | ResNet-18 | 0.859 | 0.834 | 0.966 | 624 |
| Abdominal CT (11 classes) | Hybrid CNN-Transformer | 0.824 | 0.819 | 0.981 | 2000 |
| Abdominal CT (11 classes) | ResNet-18 | 0.856 | 0.853 | 0.985 | 2000 |
| Brain MRI (4 classes) | Hybrid CNN-Transformer | 0.707 | 0.699 | 0.876 | 600 |
| Brain MRI (4 classes) | ResNet-18 | 0.798 | 0.792 | 0.936 | 600 |
| Brain MRA volumes | Hybrid CNN-Transformer | 0.887 | 0.470 | 0.702 | 382 |
| Brain MRA volumes | Compact CNN | 0.887 | 0.470 | 0.762 | 382 |

### Federated vs centralised (ECG task, test n = 1200)

Three nodes trained on a partitioned subset of 1800 records
(partitions of 795, 573 and 432 records), four communication rounds of
one local epoch each.

| Round | Accuracy | Macro F1 | Macro AUC |
|---|---|---|---|
| 1 | 0.553 | 0.142 | 0.699 |
| 2 | 0.554 | 0.150 | 0.711 |
| 3 | 0.600 | 0.261 | 0.730 |
| 4 | 0.638 | 0.359 | 0.762 |

Centralised training on the identical subset reaches 0.696 accuracy,
0.471 macro F1 and 0.801 macro AUC. The federated model trails the
centralised one at this round count, which is the expected trade-off
for keeping records at their own node.

## Project structure

```
mednexus/
  config.py            paths, seeds, training configurations
  data/                record and image loaders (generic data directory)
  models/              ECG encoder, tabular encoder, fusion, imaging
  explain/             SHAP tabular explanations, Grad-CAM++
  train/               training and evaluation entry points
  federated/           Flower client and the federated run
  predict.py           Monte Carlo Dropout prediction format
app/                   Flask platform (routes, auth, templates, static)
scripts/               command-line entry points for training runs
tests/                 pytest suite
results/               measured metrics and figures from the runs
artifacts/             trained model weights used by the platform
```

## Running

The code reads data from a configurable data directory: a folder with
a `metadata.csv` and waveform files for the ECG records, and an
`imaging/` subfolder with one folder per imaging task. Point the
`MEDNEXUS_DATA_DIR` environment variable at it (a sibling folder named
`mednexus_data` is used by default).

```bash
pip install -r requirements.txt

python scripts/train_ecg.py          # ECG branch, fusion, baselines
python scripts/train_imaging.py      # imaging branch and baselines
python scripts/run_federated.py      # federated simulation + comparison

python run.py                        # web platform on http://127.0.0.1:5000
python -m pytest tests/              # test suite
```

Seeded platform accounts (change before any real use):

| Username | Password | Role |
|---|---|---|
| rizwan | rizwan123 | admin |
| khan | khan123 | doctor |
| ahmad | ahmad123 | reception |
| mosa | mosa123 | doctor |

## Limitations

- The hybrid imaging encoder is a compact model trained for a limited
  number of epochs on CPU hardware; the ResNet-18 baseline outperforms
  it on the planar tasks reported here. The comparison is reported as
  measured.
- The volumetric MRA task is heavily imbalanced (150 positive training
  volumes against 1185 negative). Training uses inverse-frequency
  class-weighted loss, which improves the ranking quality (AUC), but
  at the default decision threshold predictions still resolve to the
  majority category, as the macro F1 of 0.470 shows. This task should
  be read as preliminary.
- ECG categories are imbalanced (Normal is the majority category), so
  accuracy should be read together with macro F1.
- The federated simulation runs three nodes in one process and uses
  four communication rounds; it demonstrates the training protocol
  and its accuracy cost, not a production deployment.
- Model outputs are decision support. They carry confidence and
  explanation precisely so that a clinician can overrule them.

## Technology

Python, PyTorch, Flower, Flask, scikit-learn, SHAP, wfdb, NumPy,
pandas, matplotlib, SQLite.
