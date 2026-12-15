"""Use the same cohort, participant splits, and metrics for every model."""

import hashlib
from importlib.metadata import version
import json
import re

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from benchmark.runs import DEFAULT_SEED as SEED, write_json

VERSIONED_PACKAGES = ("numpy", "pandas", "scikit-learn", "torch", "torch-geometric")


def participant_id(session_id):
    match = re.fullmatch(r"(OAS1_\d+)_MR\d+", session_id)
    if match is None:
        raise ValueError(f"Invalid OASIS-1 session ID: {session_id!r}")
    return match.group(1)


def split_sessions(labels_by_session, *, seed=SEED):
    labels_by_participant = {}
    for session, label in sorted(labels_by_session.items()):
        participant = participant_id(session)
        previous = labels_by_participant.setdefault(participant, label)
        if previous != label:
            raise ValueError(f"Conflicting session labels for {participant}")

    participants = list(labels_by_participant)
    development, test = train_test_split(
        participants, test_size=0.2, random_state=seed,
        stratify=[labels_by_participant[p] for p in participants],
    )
    train, validation = train_test_split(
        development, test_size=0.2, random_state=seed,
        stratify=[labels_by_participant[p] for p in development],
    )
    splits = {
        split: sorted(s for s in labels_by_session if participant_id(s) in set_of_ids)
        for split, set_of_ids in (
            ("train", set(train)), ("validation", set(validation)), ("test", set(test))
        )
    }
    if any({labels_by_session[s] for s in sessions} != {0, 1} for sessions in splits.values()):
        raise ValueError("Each split needs participants from both classes")
    return splits


def benchmark_partitions(graphs, run):
    run.require_open()
    by_session = {graph.subject_id: graph for graph in graphs}
    if len(by_session) != len(graphs):
        raise ValueError("Duplicate graph session IDs")
    labels = {session: graph.y.item() for session, graph in by_session.items()}
    settings = run.settings
    split_seed = settings.get("split_seed", SEED)
    splits = split_sessions(labels, seed=split_seed)
    graph_digest = hashlib.sha256()
    for session, graph in sorted(by_session.items()):
        graph_digest.update(session.encode())
        tensors = (graph.x, graph.edge_index, graph.edge_attr)
        tensors += tuple(graph[key] for key in ("hemisphere", "homologous_pair") if key in graph)
        for tensor in tensors:
            array = tensor.detach().cpu().contiguous().numpy()
            graph_digest.update(repr((array.shape, array.dtype.str)).encode())
            graph_digest.update(array.tobytes())
    manifest = {
        "seed": split_seed,
        "train_seed": settings.get("train_seed", SEED),
        "labels": labels,
        "splits": splits,
        "input_fingerprints": {
            "graphs_sha256": graph_digest.hexdigest(),
            "clinical_sha256": hashlib.sha256(run.clinical_path.read_bytes()).hexdigest(),
        },
        "package_versions": {name: version(name) for name in VERSIONED_PACKAGES},
    }
    manifest_path = run.reports / "split_manifest.json"
    if manifest_path.is_file():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Benchmark inputs changed. Start a new run in 00_setup.ipynb.")
    else:
        write_json(manifest_path, manifest)
    return tuple([by_session[s] for s in splits[name]] for name in ("train", "validation", "test"))


def record_metrics(name, run, sessions, labels, predictions, scores, *, training=None):
    run.require_open()
    manifest = json.loads((run.reports / "split_manifest.json").read_text(encoding="utf-8"))
    test_sessions = manifest["splits"]["test"]
    rows = sorted(zip(sessions, labels, predictions, scores, strict=True))
    if [row[0] for row in rows] != test_sessions:
        raise ValueError(f"{name} predictions do not match the held-out sessions")
    if any(label != manifest["labels"][session] for session, label, _, _ in rows):
        raise ValueError(f"{name} labels do not match the split manifest")
    if not np.isfinite(scores).all() or not set(predictions).issubset({0, 1}):
        raise ValueError(f"{name} produced invalid predictions or scores")

    metrics = {
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0),
        "roc_auc": roc_auc_score(labels, scores),
        "average_precision": average_precision_score(labels, scores),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }
    report = {
        **metrics,
        "benchmark_id": run.directory.name,
        "test_predictions": [
            {"session_id": session, "label": int(label), "prediction": int(prediction), "score": float(score)}
            for session, label, prediction, score in rows
        ],
        "package_versions": manifest["package_versions"],
    }
    if training is not None:
        report["training"] = training
    write_json(run.reports / f"{name}.json", report)
    return metrics
