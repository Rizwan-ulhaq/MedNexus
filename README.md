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

**Analysis records** (`app/`) — any assessment shown on an analysis
page can be saved to a patient's record with the model identifier,
full probability distribution and figure. A clinician then records
agreement or disagreement with an optional note; per-modality
agreement statistics are reported on the records page, and patients
see their own saved assessments under My Reports.

**Calibration and robustness evaluation** (`mednexus/calibration.py`,
`mednexus/evaluate_calibration.py`, `mednexus/evaluate_external.py`) —
temperature scaling and split-conformal prediction sets fitted on
validation data, external evaluation on independently obtained
collections, and a controlled domain-shift study with mitigation
measurements. Outputs land in `results/`; the fitted calibration
parameters are stored in `artifacts/calibration.json` and applied by
the analysis pages when present.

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
| Brain MRI (4 classes) | Hybrid CNN-Transformer | 0.795 | 0.787 | 0.934 | 600 |
| Brain MRI (4 classes) | ResNet-18 | 0.905 | 0.903 | 0.976 | 600 |
| Brain MRA volumes | Hybrid CNN-Transformer | 0.887 | 0.470 | 0.702 | 382 |
| Brain MRA volumes | Compact CNN | 0.887 | 0.470 | 0.762 | 382 |

### Calibration and uncertainty

Confidence values are only useful if they mean what they say, so every
model is also evaluated for calibration. A temperature fitted on the
validation split is applied to the Monte Carlo mean probabilities, and
split-conformal prediction sets are derived at 90% and 95% target
coverage. Accuracy is unchanged by temperature scaling. The analysis
pages show the calibrated confidence alongside the original estimate,
and the prediction set when it contains more than one category.
Measured on the held-out test splits (ECE = expected calibration
error, 15 bins):

| Modality | Temperature | ECE before | ECE after | 90% conformal: coverage (mean set size) | 95% conformal: coverage (mean set size) |
|---|---|---|---|---|---|
| ECG | 1.18 | 0.081 | 0.042 | 0.855 (1.74) | 0.939 (2.85) |
| Chest X-ray | 1.27 | 0.122 | 0.107 | 0.825 (1.00) | 0.825 (1.00) |
| Abdominal CT | 0.99 | 0.056 | 0.058 | 0.824 (1.00) | 0.864 (1.11) |
| Brain MRI | 1.29 | 0.071 | 0.061 | 0.905 (1.00) | 0.905 (1.00) |
| Brain MRA volumes | 1.09 | 0.020 | 0.003 | 0.914 (1.11) | 0.961 (1.39) |

Temperature scaling improves calibration where the models are
overconfident (ECG, chest X-ray, MRA); for the deployed brain MRI
model it reduces test ECE from 0.071 to 0.061 and negative
log-likelihood from 0.569 to 0.460. It is close to neutral for CT,
whose fitted temperature is near 1. Conformal coverage likewise
falls short of its targets on several tasks whose validation and
test splits come from different partitions or folds — the
split-conformal guarantee assumes exchangeability between the
calibration and evaluation data, and the shortfall measures how far
that assumption is from holding here. The deployed MRI model's
prediction sets are singletons at both target levels, so its
coverage equals its accuracy (0.905): on target at 90%, short at
95%. Full per-modality detail,
including Brier score and negative log-likelihood before and after
scaling, is recorded in `results/calibration_metrics.json`, with
reliability diagrams in `results/reliability_<task>.png`.

### Generalisation and robustness

Each model was also evaluated on data from outside its training
distribution: an independently obtained collection per modality,
mapped onto the model's categories, and — for imaging — a controlled
shift study on the internal test splits. Full detail is recorded in
`results/external_validation.json`.

External evaluation (current models):

| Modality | External accuracy | External macro-F1 | Internal test accuracy | n |
|---|---|---|---|---|
| ECG | 0.522 | 0.300 | 0.729 | 479 |
| Chest X-ray | 0.298 | 0.256 | 0.824 | 564 |
| Brain MRI | 0.964 | 0.963 | 0.905 | 800 |
| Abdominal CT | — | — | 0.824 | not available |

Performance outside the training distribution falls sharply for
the ECG and chest X-ray models. The brain MRI model is the
exception: the deployed model scores higher on the external
collection (0.964) than on its own test split (0.905), on a
class-balanced external set of 200 per category after exact- and
near-duplicate removal against the internal test split. That
direction of difference indicates the external collection sits
closer to the model's training distribution than the internal test
partition does, and residual overlap from shared upstream sources
cannot be fully excluded — the figure is a consistency check, not
evidence of robustness to a genuinely new distribution. The ECG
model drops by 0.21: the external records come from a
different recording population and equipment generation, and one of
the five platform categories has no counterpart in that collection,
so four categories were evaluated. The chest X-ray model drops the
most (−0.53): at the model's 28×28 input size it labels most of the
other hospital system's normal films as pneumonia — a clear
acquisition-shift failure, reported as measured. The external
pneumonia side rests on 23 films against 541 normal films, so that
estimate is dominated by the normal category. For abdominal CT no
external figure is reported: no independent public collection with a
defensible mapping to the eleven organ categories was found — the
other public organ-slice classification sets derive from the same
source collection as the training data in different anatomical
views, so evaluating on them would not be independent validation.

Domain-shift study (accuracy on the internal test splits; clean
accuracy in the first column):

| Task | Clean | Intensity ×0.7 | Intensity ×1.3 | Noise σ=0.05 | Noise σ=0.10 | Downscale–upscale |
|---|---|---|---|---|---|---|
| Chest X-ray | 0.824 | 0.627 | 0.766 | 0.571 | 0.383 | 0.673 |
| Abdominal CT | 0.824 | 0.285 | 0.665 | 0.811 | 0.687 | 0.296 |
| Brain MRI | 0.905 | 0.770 | 0.872 | 0.785 | 0.262 | 0.767 |
| Brain MRA volumes | 0.887 | 0.887 | 0.887 | 0.887 | 0.887 | 0.887 |

Two mitigations were measured on every shifted set. Per-image
intensity normalisation, matched to the training distribution,
recovers most of the intensity-scaling loss where that shift family
is concerned (chest X-ray 0.627 → 0.811; brain MRI 0.770 → 0.867;
CT darkening 0.285 → 0.404), but it degrades CT under brightening
and under noise (0.811 → 0.356 at σ=0.05), where per-image rescaling
amplifies the noise in low-contrast slices, and it does not help
against noise on any task — for the brain MRI model it is harmful
under moderate noise (0.785 → 0.577). Against blur it is neutral
to harmful, apart from a marginal gain for the MRI model
(0.767 → 0.787). Test-time augmentation by horizontal flip
changes accuracy by about 0.01 or less in nearly every condition
— no meaningful recovery. Gaussian noise is the most damaging
shift overall: at σ=0.10 the brain MRI model falls close to
chance (0.262 accuracy, macro F1 0.124 across four categories). The MRA row is flat because
that model's predictions resolve to the majority category under all
conditions, as noted in the limitations; its accuracy under shift
carries no information.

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
  calibration.py       temperature scaling, calibration error, conformal sets
  evaluate_calibration.py / evaluate_external.py   evaluation studies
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
- For brain MRI the ResNet-18 is the deployed model, trained on the
  full training partition and selected over the hybrid on validation
  macro F1. Its weakest category is glioma (recall 0.76), where
  confusion with meningioma persists.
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
