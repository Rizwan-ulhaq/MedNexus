"""Federated training simulation across three nodes.

The training split is partitioned between three Flower clients with a
label-skewed distribution (each node holds a different class mix, as
separate sites would). A Flower FedAvg strategy aggregates the client
updates each round. The resulting global model is evaluated on the same
held-out test split used by the centralised experiments, and compared
against a centrally trained model on the identical record subset.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import flwr as fl
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
from torch.utils.data import DataLoader

from ..config import ECGConfig, FederatedConfig, default_data_dir, results_dir, set_seed
from ..data.ecg_data import ECGDataset, class_names, load_metadata, load_split
from ..models.fusion import ECGClassifier
from ..train.common import classification_metrics, predict_probs, train_classifier
from .client import ECGClient, model_parameters, set_model_parameters


def partition_by_label_skew(labels: np.ndarray, n_clients: int, seed: int = 42):
    """Split indices so each client sees a different class mix."""
    rng = np.random.RandomState(seed)
    proportions = np.array([
        [0.55, 0.30, 0.15],
        [0.15, 0.55, 0.30],
        [0.30, 0.15, 0.55],
    ])
    buckets: list[list[int]] = [[] for _ in range(n_clients)]
    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        props = proportions[int(cls) % len(proportions)][:n_clients]
        props = props / props.sum()
        cuts = (np.cumsum(props) * len(idx)).astype(int)
        parts = np.split(idx, cuts[:-1])
        for client_id, part in enumerate(parts):
            buckets[client_id].extend(part.tolist())
    return [np.array(sorted(b)) for b in buckets]


def main(data_dir: str | None = None) -> dict:
    fcfg = FederatedConfig()
    ecfg = ECGConfig()
    set_seed(fcfg.seed)
    data_dir = data_dir or default_data_dir()
    os.makedirs(results_dir(), exist_ok=True)
    fcfg.save(os.path.join(results_dir(), "federated_config.json"))

    df = load_metadata(data_dir)
    classes = class_names(df)
    n_classes = len(classes)
    train = load_split(data_dir, "train", classes, ecfg.signal_length,
                       limit=fcfg.subset_size)
    test = load_split(data_dir, "test", classes, ecfg.signal_length)
    # Match the tabular standardisation used by the centralised runs.
    mu, sd = train.tabular.mean(axis=0), train.tabular.std(axis=0) + 1e-6
    train.tabular = ((train.tabular - mu) / sd).astype(np.float32)
    test.tabular = ((test.tabular - mu) / sd).astype(np.float32)

    test_loader = DataLoader(ECGDataset(test), batch_size=fcfg.batch_size)
    partitions = partition_by_label_skew(train.labels, fcfg.n_clients, fcfg.seed)
    print("partition sizes:", [len(p) for p in partitions], flush=True)

    def new_model() -> ECGClassifier:
        return ECGClassifier(n_classes, n_leads=ecfg.n_leads,
                             conv_channels=ecfg.conv_channels,
                             hidden_size=ecfg.hidden_size, embed_dim=ecfg.embed_dim,
                             dropout=ecfg.dropout)

    clients = [
        ECGClient(new_model(), train.signals[idx], train.tabular[idx], train.labels[idx],
                  batch_size=fcfg.batch_size, lr=fcfg.lr)
        for idx in partitions
    ]

    strategy = fl.server.strategy.FedAvg()
    global_model = new_model()
    global_params = model_parameters(global_model)

    t0 = time.time()
    round_metrics = []
    for rnd in range(1, fcfg.rounds + 1):
        results = []
        for client in clients:
            params, n, _ = client.fit(global_params, {"local_epochs": fcfg.local_epochs})
            results.append((client, fl.common.FitRes(
                status=fl.common.Status(code=fl.common.Code.OK, message=""),
                parameters=ndarrays_to_parameters(params), num_examples=n, metrics={})))
        aggregated, _ = strategy.aggregate_fit(rnd, results, [])
        global_params = parameters_to_ndarrays(aggregated)
        set_model_parameters(global_model, global_params)
        probs, y = predict_probs(global_model, test_loader, "cpu", True)
        m = classification_metrics(y, probs)
        round_metrics.append({"round": rnd, **m})
        print(f"[federated] round {rnd}: test acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f}",
              flush=True)

    federated_final = round_metrics[-1]

    # Centralised comparison on the identical subset.
    central_model = new_model()
    subset = ECGDataset(train)
    train_loader = DataLoader(subset, batch_size=fcfg.batch_size, shuffle=True)
    train_classifier(central_model, train_loader, None,
                     epochs=fcfg.rounds * fcfg.local_epochs, lr=fcfg.lr,
                     weight_decay=1e-4, device="cpu", multimodal=True,
                     log_prefix="centralised")
    probs, y = predict_probs(central_model, test_loader, "cpu", True)
    centralised = classification_metrics(y, probs)

    out = {
        "n_clients": fcfg.n_clients,
        "rounds": fcfg.rounds,
        "local_epochs": fcfg.local_epochs,
        "subset_size": int(len(train.labels)),
        "partition_sizes": [int(len(p)) for p in partitions],
        "round_metrics": round_metrics,
        "federated_final": federated_final,
        "centralised_same_subset": centralised,
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(results_dir(), "federated_metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2), flush=True)
    return out


if __name__ == "__main__":
    main()
