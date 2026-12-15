"""Train neural classifiers with validation-based checkpoint selection."""

import random

import numpy as np
from sklearn.metrics import f1_score
import torch
from torch_geometric.loader import DataLoader

from benchmark.evaluation import SEED, record_metrics


def load_graphs(run):
    if not run.graph_path.is_file():
        raise FileNotFoundError(f"Run 02_Graph_Construction.ipynb to create {run.graph_path}")
    # This artifact contains PyG objects and must come from the local construction notebook.
    return torch.load(run.graph_path, map_location="cpu", weights_only=False)


def predict(model, loader, device):
    model.eval()
    sessions, labels, logits = [], [], []
    with torch.inference_mode():
        for batch in loader:
            sessions.extend(batch.subject_id)
            labels.append(batch.y)
            logits.append(model(batch.to(device, non_blocking=device.type == "cuda")))
    outputs = torch.cat(logits).cpu()
    return (
        sessions,
        torch.cat(labels).tolist(),
        outputs.argmax(dim=1).tolist(),
        outputs.softmax(dim=1)[:, 1].tolist(),
    )


def train_classifier(name, build_model, partitions, run, *, epochs=100, patience=20,
                     objective=None, experiment=None, diagnostics=None):
    run.require_open()
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")
    seed = run.settings.get("train_seed", SEED)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, validation, test = partitions
    use_cuda = device.type == "cuda"
    train_loader = DataLoader(train, batch_size=16, pin_memory=use_cuda, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    validation_loader = DataLoader(validation, batch_size=16, pin_memory=use_cuda)
    test_loader = DataLoader(test, batch_size=16, pin_memory=use_cuda)
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=5e-4)
    counts = torch.bincount(torch.tensor([g.y.item() for g in train]), minlength=2)
    if torch.any(counts == 0):
        raise ValueError("Both classes must be present in the training split")
    weights = (counts.sum() / (2 * counts)).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    best_f1 = -1.0
    best_epoch = 0
    validation_history = []

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device, non_blocking=use_cuda)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch), batch.y) if objective is None else objective(model, batch, criterion)
            loss.backward()
            optimizer.step()

        _, labels, predictions, _ = predict(model, validation_loader, device)
        val_f1 = f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0)
        validation_history.append({"epoch": epoch, "validation_macro_f1": val_f1})
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0:
            print(f"{name} epoch {epoch}: validation macro F1 = {val_f1:.4f}")
        if epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    run.require_open()
    torch.save(best_state, run.checkpoints / f"{name}.pt")
    training = {
        "device": str(device),
        "seed": seed,
        "best_epoch": best_epoch,
        "epoch_budget": epochs,
        "patience": patience,
        "validation_history": validation_history,
    }
    if experiment is not None:
        training["experiment"] = experiment
    if diagnostics is not None:
        model.eval()
        with torch.inference_mode():
            training["holdout_diagnostics"] = diagnostics(model, test_loader, device)
    metrics = record_metrics(name, run, *predict(model, test_loader, device), training=training)
    print(f"{name} test metrics (checkpoint epoch {best_epoch}): {metrics}")
    return metrics
