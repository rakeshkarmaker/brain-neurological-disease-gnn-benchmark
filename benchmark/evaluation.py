"""Use the same cohort, participant splits, and metrics for every model."""

import hashlib
from importlib.metadata import version
import json
from os import fdopen
from pathlib import Path
import re
from tempfile import mkstemp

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

from config.paths import MODELS_DIR, PROCESSED_DIR, RESULTS_DIR

SEED = 42
GRAPH_PATH = Path(PROCESSED_DIR) / "oasis_labeled_graphs.pt"
CLINICAL_PATH = Path(PROCESSED_DIR) / "oasis_processed_metadata.csv"
VERSIONED_PACKAGES = ("numpy", "pandas", "scikit-learn", "torch", "torch-geometric")


def write_json(path, payload):
    # Publish complete reports even when training and reporting run in separate kernels.
    descriptor, filename = mkstemp(dir=path.parent)
    temporary = Path(filename)
    try:
        with fdopen(descriptor, mode="w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def participant_id(session_id):
    match = re.fullmatch(r"(OAS1_\d+)_MR\d+", session_id)
    if match is None:
        raise ValueError(f"Invalid OASIS-1 session ID: {session_id!r}")
    return match.group(1)


def split_sessions(labels_by_session):
    labels_by_participant = {}
    for session, label in sorted(labels_by_session.items()):
        participant = participant_id(session)
        previous = labels_by_participant.setdefault(participant, label)
        if previous != label:
            raise ValueError(f"Conflicting session labels for {participant}")

    participants = list(labels_by_participant)
    development, test = train_test_split(
        participants, test_size=0.2, random_state=SEED,
        stratify=[labels_by_participant[p] for p in participants],
    )
    train, validation = train_test_split(
        development, test_size=0.2, random_state=SEED,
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


def benchmark_partitions(graphs):
    by_session = {graph.subject_id: graph for graph in graphs}
    if len(by_session) != len(graphs):
        raise ValueError("Duplicate graph session IDs")
    labels = {session: graph.y.item() for session, graph in by_session.items()}
    splits = split_sessions(labels)
    graph_digest = hashlib.sha256()
    for session, graph in sorted(by_session.items()):
        graph_digest.update(session.encode())
        for tensor in (graph.x, graph.edge_index, graph.edge_attr):
            array = tensor.detach().cpu().contiguous().numpy()
            graph_digest.update(repr((array.shape, array.dtype.str)).encode())
            graph_digest.update(array.tobytes())
    manifest = {
        "seed": SEED,
        "labels": labels,
        "splits": splits,
        "input_fingerprints": {
            "graphs_sha256": graph_digest.hexdigest(),
            "clinical_sha256": hashlib.sha256(CLINICAL_PATH.read_bytes()).hexdigest() if CLINICAL_PATH.is_file() else None,
        },
        "package_versions": {name: version(name) for name in VERSIONED_PACKAGES},
    }
    run_id = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:12]
    output_dir = Path(RESULTS_DIR) / "benchmark" / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "split_manifest.json", manifest)
    return (
        tuple([by_session[s] for s in splits[name]] for name in ("train", "validation", "test")),
        output_dir,
    )


def model_path(output_dir, name, suffix):
    directory = Path(MODELS_DIR) / "benchmark" / output_dir.name
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{name}.{suffix}"


def record_metrics(name, output_dir, sessions, labels, predictions, scores, *, training=None):
    manifest = json.loads((output_dir / "split_manifest.json").read_text(encoding="utf-8"))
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
        "benchmark_id": output_dir.name,
        "test_predictions": [
            {"session_id": session, "label": int(label), "prediction": int(prediction), "score": float(score)}
            for session, label, prediction, score in rows
        ],
        "package_versions": manifest["package_versions"],
    }
    if training is not None:
        report["training"] = training
    write_json(output_dir / f"{name}.json", report)
    return metrics
