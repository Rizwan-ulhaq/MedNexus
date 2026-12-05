"""Federated client holding one node's partition of the training data.

Implemented as a Flower ``NumPyClient``: the client trains the shared
ECG classifier locally and returns updated weights; it never exposes
its local records.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import flwr as fl
from torch.utils.data import DataLoader, TensorDataset

from ..models.fusion import ECGClassifier


def model_parameters(model: nn.Module) -> list[np.ndarray]:
    return [val.detach().cpu().numpy() for val in model.state_dict().values()]


def set_model_parameters(model: nn.Module, parameters: list[np.ndarray]) -> None:
    state = {key: torch.tensor(value) for key, value in
             zip(model.state_dict().keys(), parameters)}
    model.load_state_dict(state, strict=True)


class ECGClient(fl.client.NumPyClient):
    def __init__(self, model: ECGClassifier, signals: np.ndarray,
                 tabular: np.ndarray, labels: np.ndarray,
                 batch_size: int = 64, lr: float = 1e-3):
        self.model = model
        dataset = TensorDataset(torch.from_numpy(signals), torch.from_numpy(tabular),
                                torch.from_numpy(labels))
        self.loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        self.lr = lr
        self.n = len(labels)

    def get_parameters(self, config):
        return model_parameters(self.model)

    def fit(self, parameters, config):
        set_model_parameters(self.model, parameters)
        epochs = int(config.get("local_epochs", 1))
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        self.model.train()
        for _ in range(epochs):
            for signal, tabular, y in self.loader:
                logits = self.model(signal, tabular)
                loss = criterion(logits, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
        return model_parameters(self.model), self.n, {}

    def evaluate(self, parameters, config):
        set_model_parameters(self.model, parameters)
        criterion = nn.CrossEntropyLoss()
        self.model.eval()
        loss, correct = 0.0, 0
        with torch.no_grad():
            for signal, tabular, y in self.loader:
                logits = self.model(signal, tabular)
                loss += criterion(logits, y).item() * len(y)
                correct += int((logits.argmax(dim=1) == y).sum())
        return loss / self.n, self.n, {"accuracy": correct / self.n}
