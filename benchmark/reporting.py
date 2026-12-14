"""Compare held-out model results with participant-level resampling."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmark.evaluation import SEED, participant_id

METRIC_TITLES = {"balanced_accuracy": "Balanced accuracy", "macro_f1": "Macro F1"}
MODEL_TITLES = {
    "clinical_logistic_regression": "Clinical logistic regression",
    "gcn": "GCN",
    "gcn_clinical": "GCN + clinical features",
    "gcn_regional_summary": "GCN + regional summaries",
    "gat": "GAT",
    "logistic_regression": "Regional logistic regression",
    "majority": "Majority class",
    "random_forest": "Regional random forest",
    "regional_mlp": "Regional MLP",
    "svm": "Regional SVM",
}
BOOTSTRAP_DRAWS = 2000


def participant_intervals(rows, *, draws=BOOTSTRAP_DRAWS, seed=SEED):
    """Stratified percentile intervals for session-level metrics on a fixed holdout."""
    tables = {}
    for row in rows:
        participant = participant_id(row["session_id"])
        table = tables.setdefault(participant, np.zeros((2, 2), dtype=np.int64))
        table[row["label"], row["prediction"]] += 1

    counts = np.stack([tables[key] for key in sorted(tables)])
    by_class = counts.sum(axis=2) > 0
    if np.any(by_class.sum(axis=1) != 1) or not by_class.any(axis=0).all():
        raise ValueError("Participant bootstrap needs one label per participant and both classes")

    rng = np.random.default_rng(seed)
    bootstrapped = np.zeros((draws, 4), dtype=np.int64)
    for present in by_class.T:
        group = counts[present].reshape(-1, 4)
        size = len(group)
        # Weight a participant's entire confusion table each time it is sampled.
        weights = rng.multinomial(size, np.full(size, 1 / size), size=draws)
        bootstrapped += weights @ group

    tn, fp, fn, tp = bootstrapped.T
    balanced = (tn / (tn + fp) + tp / (tp + fn)) / 2
    macro_f1 = (2 * tn / (2 * tn + fp + fn) + 2 * tp / (2 * tp + fp + fn)) / 2
    return {metric: np.quantile(values, [0.025, 0.975]) for metric, values in (
        ("balanced_accuracy", balanced), ("macro_f1", macro_f1),
    )}


def compare_models(output_dir):
    manifest = json.loads((output_dir / "split_manifest.json").read_text(encoding="utf-8"))
    if "input_fingerprints" not in manifest:
        raise ValueError("This cohort predates input fingerprinting. Rerun the model notebooks.")
    expected = [(session, manifest["labels"][session]) for session in manifest["splits"]["test"]]
    n_sessions = len(expected)
    n_participants = len({participant_id(session) for session, _ in expected})
    summaries = []
    legacy_reports = []
    for path in sorted(output_dir.glob("*.json")):
        if path.stem == "split_manifest":
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        if "test_predictions" not in result or "benchmark_id" not in result:
            legacy_reports.append(path.stem)
            continue
        if result["benchmark_id"] != output_dir.name:
            raise ValueError(f"{path.name} came from a different benchmark run")
        rows = result["test_predictions"]
        if sorted((row["session_id"], row["label"]) for row in rows) != expected:
            raise ValueError(f"{path.name} does not match the held-out cohort")
        summary = {
            "model": path.stem,
            "test_sessions": n_sessions,
            "test_participants": n_participants,
            **{metric: result[metric] for metric in (
                "accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "average_precision",
            )},
        }
        for metric, (lower, upper) in participant_intervals(rows).items():
            summary[f"{metric}_lower_95"] = lower
            summary[f"{metric}_upper_95"] = upper
        summaries.append(summary)

    if not summaries:
        raise ValueError("Run at least one model notebook to generate held-out predictions.")
    summary = pd.DataFrame(summaries)
    summary.to_csv(output_dir / "model_comparison.csv", index=False)
    plot_comparison(summary, output_dir)
    return summary, legacy_reports


def plot_comparison(summary, output_dir):
    labels = [MODEL_TITLES.get(name, name.replace("_", " ")) for name in summary["model"]]
    rows = np.arange(len(labels))
    subtitle = (
        f"{summary['test_sessions'].iloc[0]} sessions from {summary['test_participants'].iloc[0]} held-out participants"
        f"  |  95% intervals from {BOOTSTRAP_DRAWS:,} stratified participant bootstrap samples"
    )
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        fig = plt.figure(figsize=(9.2, max(3.1, 1.85 + 0.34 * len(labels))), layout="constrained")
        grid = fig.add_gridspec(2, 2, height_ratios=[1, 0.15])
        for index, (metric, title) in enumerate(METRIC_TITLES.items()):
            ax = fig.add_subplot(grid[0, index])
            ax.hlines(rows, summary[f"{metric}_lower_95"], summary[f"{metric}_upper_95"],
                      color="#365563", linewidth=1.5)
            ax.scatter(summary[metric], rows, color="#14667F", edgecolor="white",
                       linewidth=0.6, s=40, zorder=3)
            ax.set(title=title, xlim=(-0.02, 1.02), ylim=(len(rows) - 0.5, -0.5))
            ax.set_xticks(np.linspace(0, 1, 6))
            ax.set_yticks(rows, labels if index == 0 else [""] * len(labels))
            ax.tick_params(axis="y", length=0)
            ax.grid(axis="x", color="#D0D5D8", linewidth=0.65)
            ax.set_axisbelow(True)
        footer = fig.add_subplot(grid[1, :])
        footer.axis("off")
        footer.text(0, 0.5, subtitle, fontsize=9, va="center", transform=footer.transAxes)
        fig.suptitle("OASIS-1 holdout model comparison", fontsize=14, fontweight="bold")
        fig.savefig(output_dir / "model_comparison.png", dpi=200, facecolor="white")
        fig.savefig(output_dir / "model_comparison.pdf", facecolor="white")
        plt.close(fig)
