"""Train and evaluate the ECG branch, the tabular branch, their fusion,
and classical baselines, on patient-separated splits.

Outputs (under the project ``results/`` and ``artifacts/`` folders):
per-model test metrics, an ablation table, a figure drawn from a real
test record, and the trained fusion and tabular model weights.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from ..config import ECGConfig, artifacts_dir, default_data_dir, results_dir, set_seed
from ..data.ecg_data import ECGDataset, class_names, load_metadata, load_split, N_TABULAR
from ..models.ecg_encoder import ECGAutoencoder, ECGEncoder
from ..models.fusion import ECGClassifier, FusionClassifier, TabularClassifier
from .common import classification_metrics, predict_probs, train_classifier


def fit_baselines(train, test) -> dict:
    """Classical baselines on the tabular feature set, with cross-validated
    training scores and held-out test metrics."""
    out = {}
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
    for name, model in (("logistic_regression", lr), ("random_forest", rf)):
        cv = cross_val_score(model, train.tabular, train.labels, cv=3,
                             scoring="accuracy")
        model.fit(train.tabular, train.labels)
        prob = model.predict_proba(test.tabular)
        # Align probability columns with the global class order.
        full = np.zeros((len(test.labels), prob.shape[1]))
        full[:, :] = prob
        metrics = classification_metrics(test.labels, full)
        metrics["cv3_train_accuracy_mean"] = float(cv.mean())
        metrics["cv3_train_accuracy_std"] = float(cv.std())
        out[name] = metrics
    return out


def pretrain_autoencoder(encoder: ECGEncoder, train_signals: np.ndarray,
                         cfg: ECGConfig, device: str) -> ECGAutoencoder:
    ae = ECGAutoencoder(encoder, n_leads=cfg.n_leads, signal_length=cfg.signal_length).to(device)
    opt = torch.optim.AdamW(ae.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.MSELoss()
    signals = torch.from_numpy(train_signals)
    for epoch in range(cfg.ae_epochs):
        ae.train()
        total, seen = 0.0, 0
        for i in range(0, len(signals), cfg.batch_size):
            batch = signals[i:i + cfg.batch_size].to(device)
            rec = ae(batch)
            loss = loss_fn(rec, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
            seen += len(batch)
        print(f"[ae-pretrain] epoch {epoch + 1}/{cfg.ae_epochs} mse={total / seen:.5f}", flush=True)
    return ae


def plot_example_record(signals: np.ndarray, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    record = signals[0]  # (12, L) already normalised
    fig, axes = plt.subplots(6, 2, figsize=(10, 9), sharex=True)
    lead_names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    for i, ax in enumerate(axes.flat):
        ax.plot(record[i], linewidth=0.7)
        ax.set_ylabel(lead_names[i], fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle("Example 12-lead ECG record (held-out test split)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(data_dir: str | None = None) -> dict:
    cfg = ECGConfig()
    set_seed(cfg.seed)
    device = "cpu"
    data_dir = data_dir or default_data_dir()
    os.makedirs(results_dir(), exist_ok=True)
    os.makedirs(artifacts_dir(), exist_ok=True)
    cfg.save(os.path.join(results_dir(), "ecg_config.json"))

    df = load_metadata(data_dir)
    classes = class_names(df)
    n_classes = len(classes)
    print("classes:", classes, flush=True)

    raw_train = load_split(data_dir, "train", classes, cfg.signal_length)
    raw_val = load_split(data_dir, "val", classes, cfg.signal_length)
    raw_test = load_split(data_dir, "test", classes, cfg.signal_length)

    # Standardise tabular features with training-split statistics.
    mu, sd = raw_train.tabular.mean(axis=0), raw_train.tabular.std(axis=0) + 1e-6
    np.savez(os.path.join(artifacts_dir(), "ecg_tabular_scaler.npz"), mean=mu, std=sd)
    for split in (raw_train, raw_val, raw_test):
        split.tabular = ((split.tabular - mu) / sd).astype(np.float32)

    loaders = {
        name: DataLoader(ECGDataset(split), batch_size=cfg.batch_size, shuffle=(name == "train"))
        for name, split in (("train", raw_train), ("val", raw_val), ("test", raw_test))
    }

    results: dict = {"classes": classes, "split_sizes": {
        "train": len(raw_train.labels), "val": len(raw_val.labels), "test": len(raw_test.labels)}}

    # --- Classical baselines -------------------------------------------
    t0 = time.time()
    results["baselines"] = fit_baselines(raw_train, raw_test)
    print("baselines done", results["baselines"], flush=True)

    # --- Autoencoder pretraining ---------------------------------------
    encoder = ECGEncoder(cfg.n_leads, cfg.conv_channels, cfg.hidden_size,
                         cfg.embed_dim, cfg.dropout)
    pretrain_autoencoder(encoder, raw_train.signals, cfg, device)

    # --- Signal-only classifier ----------------------------------------
    ecg_model = ECGClassifier(n_classes, encoder=encoder)
    train_classifier(ecg_model, loaders["train"], loaders["val"], cfg.epochs,
                     cfg.lr, cfg.weight_decay, device, True, "ecg-only")
    prob_ecg, y_test = predict_probs(ecg_model, loaders["test"], device, True)
    results["ecg_only"] = classification_metrics(y_test, prob_ecg)

    # --- Tabular-only classifier ---------------------------------------
    tab_model = TabularClassifier(N_TABULAR, n_classes, cfg.embed_dim, cfg.dropout)
    train_classifier(tab_model, loaders["train"], loaders["val"], cfg.epochs,
                     cfg.lr, cfg.weight_decay, device, True, "tabular-only")
    prob_tab, _ = predict_probs(tab_model, loaders["test"], device, True)
    results["tabular_only"] = classification_metrics(y_test, prob_tab)

    # --- Late fusion (probability averaging) ---------------------------
    prob_late = 0.5 * prob_ecg + 0.5 * prob_tab
    results["late_fusion"] = classification_metrics(y_test, prob_late)

    # --- Cross-modal attention fusion ----------------------------------
    fusion_encoder = ECGEncoder(cfg.n_leads, cfg.conv_channels, cfg.hidden_size,
                                cfg.embed_dim, cfg.dropout)
    fusion_encoder.load_state_dict(encoder.state_dict())
    fusion_model = FusionClassifier(N_TABULAR, n_classes, encoder=fusion_encoder,
                                    embed_dim=cfg.embed_dim, dropout=cfg.dropout)
    train_classifier(fusion_model, loaders["train"], loaders["val"], cfg.epochs,
                     cfg.lr, cfg.weight_decay, device, True, "fusion")
    prob_fusion, _ = predict_probs(fusion_model, loaders["test"], device, True)
    results["cross_attention_fusion"] = classification_metrics(y_test, prob_fusion)

    results["ablation"] = {
        "tabular_only": results["tabular_only"],
        "ecg_only": results["ecg_only"],
        "late_fusion": results["late_fusion"],
        "cross_attention_fusion": results["cross_attention_fusion"],
    }
    results["training_seconds"] = round(time.time() - t0, 1)

    # --- Artifacts -------------------------------------------------------
    torch.save({"state_dict": fusion_model.state_dict(), "classes": classes,
                "config": cfg.__dict__},
               os.path.join(artifacts_dir(), "ecg_fusion.pt"))
    torch.save({"state_dict": tab_model.state_dict(), "classes": classes,
                "config": cfg.__dict__},
               os.path.join(artifacts_dir(), "ecg_tabular.pt"))
    torch.save({"state_dict": ecg_model.state_dict(), "classes": classes,
                "config": cfg.__dict__},
               os.path.join(artifacts_dir(), "ecg_only.pt"))
    # A held-out record kept with the artifacts for the analysis page.
    np.savez(os.path.join(artifacts_dir(), "ecg_demo_record.npz"),
             signal=raw_test.signals[0], tabular=raw_test.tabular[0],
             label=int(raw_test.labels[0]), record_id=int(raw_test.record_ids[0]))
    plot_example_record(raw_test.signals, os.path.join(results_dir(), "ecg_example.png"))

    with open(os.path.join(results_dir(), "ecg_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2), flush=True)
    return results


if __name__ == "__main__":
    main()
