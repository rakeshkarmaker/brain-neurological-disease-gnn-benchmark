"""Compare held-out model results with participant-level resampling."""

from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from benchmark.ablation import ABLATION_MODELS
from benchmark.evaluation import SEED, participant_id
from benchmark.runs import write_json

METRIC_TITLES = {"balanced_accuracy": "Balanced accuracy", "macro_f1": "Macro F1", "roc_auc": "ROC AUC"}
MODEL_TITLES = {
    "age_logistic_regression": "Age-only logistic regression",
    "demographics_logistic_regression": "Demographics logistic regression",
    "morphometry_logistic_regression": "Morphometry logistic regression",
    "clinical_logistic_regression": "Demographics + morphometry logistic regression",
    "gcn": "GCN",
    "gcn_self_only": "GCN with self-loops only",
    "gcn_clinical": "GCN + demographics and morphometry",
    "gcn_regional_summary": "GCN + regional summaries",
    "regional_summary_mlp": "Regional summaries MLP",
    "gat": "GAT",
    "logistic_regression": "Regional logistic regression",
    "majority": "Majority class",
    "random_forest": "Regional random forest",
    "regional_mlp": "Regional MLP",
    "svm": "Regional SVM",
}
BOOTSTRAP_DRAWS = 2000
NEURAL_MODELS = {
    "gcn", "gat", "regional_mlp", "gcn_regional_summary", "gcn_clinical",
    "gcn_self_only", "regional_summary_mlp",
}
ABLATION_CONTRASTS = {
    "term_vs_uniform": {"ablation_term": 1, "ablation_uniform": -1},
    "combined_vs_term": {"ablation_term_hacl": 1, "ablation_term": -1},
    "combined_vs_hacl": {"ablation_term_hacl": 1, "ablation_hacl": -1},
    "term_hacl_interaction": {
        "ablation_term_hacl": 1, "ablation_term": -1, "ablation_hacl": -1, "ablation_baseline": 1,
    },
}
MAIN_CONTRASTS = {
    "gcn_vs_self_only": {"gcn": 1, "gcn_self_only": -1},
    "gcn_plus_summaries_vs_summaries_only": {"gcn_regional_summary": 1, "regional_summary_mlp": -1},
}


def missing_artifacts(run):
    artifacts = [
        run.clinical_path, run.graph_path, run.data / "graph_exclusions.csv",
        run.data / "dataset_info.json", run.data / "aal_spm12.nii.gz",
        run.reports / "model_comparison.csv",
        run.reports / "model_contrasts.csv", run.reports / "age_matched_sensitivity.csv",
        *(run.figures / name for name in (
            "basic_analysis.png", "template_connectivity_matrix.png", "connectivity_matrix.png",
            "graph_structure.png", "node_features_distribution.png", "brain_regions.png",
            "graph_properties.png", "model_comparison.png", "model_comparison.pdf",
        )),
        *(run.checkpoints / f"{name}.pt" for name in sorted(NEURAL_MODELS)),
        *(run.models / f"{name}.pkl" for name in sorted(
            (MODEL_TITLES.keys() - NEURAL_MODELS) | {"gcn_regional_summary_scaler", "gcn_clinical_preprocessing"}
        )),
        *(run.reports / f"{name}.json" for name in MODEL_TITLES),
    ]
    if run.includes_ablations:
        artifacts.extend([
            run.reports / "ablation_comparison.csv",
            run.reports / "ablation_contrasts.csv", run.reports / "gcn_reference_check.json",
            run.figures / "ablation_comparison.png", run.figures / "ablation_comparison.pdf",
            *(run.reports / f"{name}.json" for name in ABLATION_MODELS),
            *(run.checkpoints / f"{name}.pt" for name in ABLATION_MODELS),
        ])
    return [
        path.relative_to(run.directory).as_posix() for path in artifacts
        if not path.is_file() or path.stat().st_size == 0
    ]


def participant_scores(rows, *, draws=BOOTSTRAP_DRAWS, seed=SEED):
    """Resample participant confusion tables in a deterministic order within each class."""
    tables = {}
    for row in rows:
        participant = participant_id(row["session_id"])
        table = tables.setdefault(participant, np.zeros((2, 2), dtype=np.int64))
        table[row["label"], row["prediction"]] += 1

    participants = sorted(tables)
    counts = np.stack([tables[key] for key in participants])
    by_class = counts.sum(axis=2) > 0
    if np.any(by_class.sum(axis=1) != 1) or not by_class.any(axis=0).all():
        raise ValueError("Participant bootstrap needs one label per participant and both classes")

    rng = np.random.default_rng(seed)
    weights = np.zeros((draws, len(participants)), dtype=np.int64)
    for present in by_class.T:
        size = int(present.sum())
        # Weight a participant's entire confusion table each time it is sampled.
        weights[:, present] = rng.multinomial(size, np.full(size, 1 / size), size=draws)

    tn, fp, fn, tp = (weights @ counts.reshape(-1, 4)).T
    balanced = (tn / (tn + fp) + tp / (tp + fn)) / 2
    macro_f1 = (2 * tn / (2 * tn + fp + fn) + 2 * tp / (2 * tp + fp + fn)) / 2
    scores = {"balanced_accuracy": balanced, "macro_f1": macro_f1}
    if all("score" in row for row in rows):
        ordered = sorted(rows, key=lambda row: row["score"])
        columns = {key: i for i, key in enumerate(participants)}
        session_weights = weights[:, [columns[participant_id(row["session_id"])] for row in ordered]]
        labels = np.array([row["label"] for row in ordered])
        # Group equal scores so each cross-class tie receives half credit.
        values = np.array([row["score"] for row in ordered])
        starts = np.r_[0, np.flatnonzero(np.diff(values)) + 1]
        positive = np.add.reduceat(session_weights * labels, starts, axis=1)
        negative = np.add.reduceat(session_weights * (1 - labels), starts, axis=1)
        wins = (positive * (negative.cumsum(axis=1) - 0.5 * negative)).sum(axis=1)
        scores["roc_auc"] = wins / (positive.sum(axis=1) * negative.sum(axis=1))
    return scores


def participant_intervals(rows, *, draws=BOOTSTRAP_DRAWS, seed=SEED):
    """Stratified percentile intervals for session-level metrics on a fixed holdout."""
    return {metric: np.quantile(scores, [0.025, 0.975])
            for metric, scores in participant_scores(rows, draws=draws, seed=seed).items()}


def write_contrasts(path, contrasts, points, distributions):
    rows = []
    for name, terms in contrasts.items():
        if not terms.keys() <= distributions.keys():
            continue
        for metric in METRIC_TITLES:
            delta = sum(weight * points[model][metric] for model, weight in terms.items())
            draws = sum(weight * distributions[model][metric] for model, weight in terms.items())
            lower, upper = np.quantile(draws, [0.025, 0.975])
            rows.append((name, metric, delta, lower, upper))
    pd.DataFrame(rows, columns=["contrast", "metric", "delta", "lower_95", "upper_95"]).to_csv(path, index=False)


def age_matched_sessions(expected, ages, *, caliper=3):
    """Choose one age-observed session per participant, then match across labels."""
    eligible = {}
    for session, label in sorted(expected):
        age = ages.get(session, np.nan)
        if pd.notna(age) and np.isfinite(age):
            eligible.setdefault(participant_id(session), (session, label, age))
    negative, positive = ([row for row in eligible.values() if row[1] == label] for label in (0, 1))
    if not negative or not positive:
        return []
    difference = np.abs(np.subtract.outer([row[2] for row in negative], [row[2] for row in positive]))
    # Invalid assignments cost more than all valid matches together.
    cost = np.where(difference <= caliper, difference, (min(difference.shape) + 1) * (caliper + 1))
    left, right = linear_sum_assignment(cost)
    return [(negative[i][0], positive[j][0], difference[i, j])
            for i, j in zip(left, right) if difference[i, j] <= caliper]


def write_age_sensitivity(run, expected, reports, manifest):
    metadata_bytes = run.clinical_path.read_bytes()
    if sha256(metadata_bytes).hexdigest() != manifest["input_fingerprints"]["clinical_sha256"]:
        raise ValueError("Metadata changed after the split manifest was written. Start a new run.")
    metadata = pd.read_csv(BytesIO(metadata_bytes), usecols=["ID", "Age"]).set_index("ID")
    pairs = age_matched_sessions(expected, pd.to_numeric(metadata["Age"], errors="coerce"))
    matched = {session for left, right, _ in pairs for session in (left, right)}
    rows = []
    for name, predictions in reports.items():
        selected = [row for row in predictions if row["session_id"] in matched]
        row = {"model": name, "matched_pairs": len(pairs), "test_participants": len(matched)}
        if selected:
            labels, predictions, scores = zip(*((r["label"], r["prediction"], r["score"]) for r in selected))
            row.update(
                mean_pair_age_gap_years=float(np.mean([gap for _, _, gap in pairs])),
                balanced_accuracy=balanced_accuracy_score(labels, predictions),
                macro_f1=f1_score(labels, predictions, average="macro", zero_division=0),
                roc_auc=roc_auc_score(labels, scores),
            )
        rows.append(row)
    pd.DataFrame(rows).to_csv(run.reports / "age_matched_sensitivity.csv", index=False)


def check_reference(run, reference_rows):
    path = run.reports / "gcn.json"
    if not path.is_file():
        return
    result = json.loads(path.read_text(encoding="utf-8"))
    rows = sorted(result["test_predictions"], key=lambda row: row["session_id"])
    reference_rows = sorted(reference_rows, key=lambda row: row["session_id"])
    if (result.get("benchmark_id") != run.directory.name
            or [(r["session_id"], r["label"]) for r in rows]
            != [(r["session_id"], r["label"]) for r in reference_rows]):
        raise ValueError("The 04a GCN reference does not match the ablation holdout.")
    delta = max(abs(a["score"] - b["score"]) for a, b in zip(rows, reference_rows))
    disagreements = sum(a["prediction"] != b["prediction"] for a, b in zip(rows, reference_rows))
    write_json(run.reports / "gcn_reference_check.json", {
        "maximum_absolute_score_difference": delta,
        "prediction_disagreements": disagreements,
        "matches_within_tolerance": delta <= 1e-6 and disagreements == 0,
    })


def compare_models(run, *, ablations=False):
    if ablations and not run.includes_ablations:
        raise ValueError("Select an extended OASIS-1 run to compare the 07 notebooks.")
    basename = "ablation_comparison" if ablations else "model_comparison"
    model_names = ABLATION_MODELS if ablations else MODEL_TITLES
    summary_path = run.reports / f"{basename}.csv"
    if run.is_complete:
        return pd.read_csv(summary_path), []
    manifest_path = run.reports / "split_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Run the model notebooks before generating the comparison.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = [(session, manifest["labels"][session]) for session in manifest["splits"]["test"]]
    n_sessions = len(expected)
    n_participants = len({participant_id(session) for session, _ in expected})
    summaries = []
    reports, points, model_draws = {}, {}, {}
    reference = None
    reference_points = None
    for name in model_names:
        path = run.reports / f"{name}.json"
        if not path.is_file():
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("benchmark_id") != run.directory.name:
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
        distributions = participant_scores(rows)
        reports[name], points[name], model_draws[name] = rows, summary, distributions
        for metric, scores in distributions.items():
            summary[f"{metric}_lower_95"], summary[f"{metric}_upper_95"] = np.quantile(scores, [0.025, 0.975])
        if ablations:
            if name == "ablation_baseline":
                reference = distributions
                reference_points = {metric: summary[metric] for metric in distributions}
            if reference is None:
                raise ValueError("Run 07_a first to provide the matched baseline for paired differences.")
            for metric, scores in distributions.items():
                summary[f"{metric}_delta"] = summary[metric] - reference_points[metric]
                lower, upper = np.quantile(scores - reference[metric], [0.025, 0.975])
                summary[f"{metric}_delta_lower_95"] = lower
                summary[f"{metric}_delta_upper_95"] = upper
        summaries.append(summary)

    if not summaries:
        raise ValueError("Run at least one model notebook to generate held-out predictions.")
    summary = pd.DataFrame(summaries)
    run.require_open()
    if ablations:
        write_contrasts(run.reports / "ablation_contrasts.csv", ABLATION_CONTRASTS, points, model_draws)
        if "ablation_baseline" in reports:
            check_reference(run, reports["ablation_baseline"])
    else:
        write_contrasts(run.reports / "model_contrasts.csv", MAIN_CONTRASTS, points, model_draws)
        write_age_sensitivity(run, expected, reports, manifest)
    summary.to_csv(summary_path, index=False)
    plot_comparison(summary, run.figures, basename=basename, ablations=ablations)
    missing = missing_artifacts(run)
    if not missing and (ablations or not run.includes_ablations):
        write_json(run.directory / "completed.json", {"completed_at": datetime.now().astimezone().isoformat()})
    return summary, missing


def plot_comparison(summary, output_dir, *, basename, ablations):
    names = {name: options[2] for name, options in ABLATION_MODELS.items()} if ablations else MODEL_TITLES
    labels = [names[name] for name in summary["model"]]
    rows = np.arange(len(labels))
    subtitle = (
        f"{summary['test_sessions'].iloc[0]} sessions from {summary['test_participants'].iloc[0]} held-out participants"
        f"  |  95% intervals from {BOOTSTRAP_DRAWS:,} stratified participant bootstrap samples"
    )
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        fig = plt.figure(figsize=(12, max(3.1, 1.85 + 0.34 * len(labels))), layout="constrained")
        grid = fig.add_gridspec(2, len(METRIC_TITLES), height_ratios=[1, 0.15])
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
        title = "OASIS-1 TERM and HACL ablation" if ablations else "OASIS-1 holdout model comparison"
        fig.suptitle(title, fontsize=14, fontweight="bold")
        fig.savefig(output_dir / f"{basename}.png", dpi=200, facecolor="white")
        fig.savefig(output_dir / f"{basename}.pdf", facecolor="white")
        plt.close(fig)
