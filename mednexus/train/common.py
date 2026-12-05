"""Shared training and evaluation helpers."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_pred = y_prob.argmax(axis=1)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "n_test": int(len(y_true)),
    }
    try:
        if y_prob.shape[1] == 2:
            auc = roc_auc_score(y_true, y_prob[:, 1])
        else:
            auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
        metrics["macro_auc"] = float(auc)
    except Exception:
        metrics["macro_auc"] = None
    return metrics


@torch.no_grad()
def predict_probs(model: nn.Module, loader: DataLoader, device: str = "cpu",
                  multimodal: bool = True) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    for batch in loader:
        if multimodal:
            signal, tabular, y = batch
            logits = model(signal.to(device), tabular.to(device))
        else:
            x, y = batch
            logits = model(x.to(device))
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def train_classifier(model: nn.Module, train_loader: DataLoader,
                     val_loader: DataLoader | None, epochs: int, lr: float,
                     weight_decay: float = 1e-4, device: str = "cpu",
                     multimodal: bool = True, log_prefix: str = "model",
                     class_weights: torch.Tensor | None = None) -> dict:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device) if class_weights is not None else None)
    history = []
    best_val = -1.0
    best_state = None
    for epoch in range(epochs):
        model.train()
        total_loss, seen = 0.0, 0
        for batch in train_loader:
            if multimodal:
                signal, tabular, y = batch
                logits = model(signal.to(device), tabular.to(device))
            else:
                x, y = batch
                logits = model(x.to(device))
            loss = criterion(logits, y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(y)
            seen += len(y)
        sched.step()
        entry = {"epoch": epoch + 1, "train_loss": total_loss / max(seen, 1)}
        if val_loader is not None:
            probs, labels = predict_probs(model, val_loader, device, multimodal)
            m = classification_metrics(labels, probs)
            entry["val_accuracy"] = m["accuracy"]
            entry["val_macro_f1"] = m["macro_f1"]
            if m["accuracy"] > best_val:
                best_val = m["accuracy"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        history.append(entry)
        print(f"[{log_prefix}] epoch {epoch + 1}/{epochs} "
              f"loss={entry['train_loss']:.4f} val_acc={entry.get('val_accuracy', float('nan')):.4f}",
              flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"history": history, "best_val_accuracy": best_val if best_val >= 0 else None}
