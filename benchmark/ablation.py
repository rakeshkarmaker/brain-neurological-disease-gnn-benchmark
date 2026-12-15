"""Matched TERM and HACL experiments on the OASIS-1 atlas graphs."""

from functools import partial

import torch
import torch.nn.functional as F

from benchmark.evaluation import benchmark_partitions
from benchmark.models import BrainGCN
from benchmark.training import load_graphs, train_classifier

ABLATION_MODELS = {
    "ablation_baseline": ("fixed", False, "Matched GCN"),
    "ablation_uniform": ("uniform", False, "GCN + shared edge scale"),
    "ablation_term": ("term", False, "GCN + TERM"),
    "ablation_hacl": ("fixed", True, "GCN + HACL"),
    "ablation_term_hacl": ("term", True, "GCN + TERM + HACL"),
}
HACL_WEIGHT = 0.3
HACL_NORM_FLOOR = 0.1


def paired_embeddings(embeddings, batch, hemisphere, pair_ids, labels):
    # Each atlas pair occurs once on each side of every graph.
    keys = batch * embeddings.shape[0] + pair_ids
    left = ((hemisphere == 0) & (pair_ids >= 0)).nonzero(as_tuple=True)[0]
    right = ((hemisphere == 1) & (pair_ids >= 0)).nonzero(as_tuple=True)[0]
    left = left[keys[left].argsort()]
    right = right[keys[right].argsort()]
    return embeddings[left], embeddings[right], labels[batch[left]]


def hemisphere_loss(embeddings, batch, hemisphere, pair_ids, labels):
    left, right, pair_labels = paired_embeddings(embeddings, batch, hemisphere, pair_ids, labels)
    # Keep cosine gradients bounded for pairs below the same floor used by the penalty.
    similarity = F.cosine_similarity(left, right, dim=1, eps=HACL_NORM_FLOOR)
    alignment = torch.where(pair_labels == 0, (1 - similarity).square(), similarity.abs())
    min_norm = torch.minimum(left.norm(dim=1), right.norm(dim=1))
    collapse = 2 * (1 - min_norm / HACL_NORM_FLOOR).clamp_min(0).square()
    return (alignment + collapse).mean()


def hacl_objective(model, batch, criterion):
    logits, embeddings = model.forward_with_embeddings(batch)
    auxiliary = hemisphere_loss(embeddings, batch.batch, batch.hemisphere, batch.homologous_pair, batch.y)
    return criterion(logits, batch.y) + HACL_WEIGHT * auxiliary


def hemisphere_diagnostics(model, loader, device):
    similarities, low_norms, labels = [], [], []
    for batch in loader:
        batch = batch.to(device)
        _, embeddings = model.forward_with_embeddings(batch)
        left, right, pair_labels = paired_embeddings(
            embeddings, batch.batch, batch.hemisphere, batch.homologous_pair, batch.y,
        )
        similarities.append(F.cosine_similarity(left, right, dim=1).cpu())
        low_norms.append((torch.minimum(left.norm(dim=1), right.norm(dim=1)) < HACL_NORM_FLOOR).cpu())
        labels.append(pair_labels.cpu())
    similarities, low_norms, labels = map(torch.cat, (similarities, low_norms, labels))
    return {
        f"cdr_{'zero' if label == 0 else 'positive'}": {
            "roi_pairs": int(mask.sum()),
            "mean_cosine": similarities[mask].mean().item(),
            "mean_absolute_cosine": similarities[mask].abs().mean().item(),
            "low_norm_pairs": int(low_norms[mask].sum()),
        }
        for label in (0, 1) for mask in (labels == label,)
    }


def run_ablation(run, name):
    if not run.includes_ablations:
        raise ValueError("Start an extended OASIS-1 run in 00_setup.ipynb for the 07 notebooks.")
    edge_mode, hacl, _ = ABLATION_MODELS[name]
    graphs = load_graphs(run)
    for graph in graphs:
        if any(key not in graph or graph[key].shape != (graph.num_nodes,)
               for key in ("hemisphere", "homologous_pair")):
            raise ValueError("Start a new run and build graphs with homologous AAL pairs in notebook 02.")
        pairs = graph.homologous_pair
        left, right = (pairs[(graph.hemisphere == side) & (pairs >= 0)].sort().values for side in (0, 1))
        if (not left.numel() or left[-1] >= graph.num_nodes
                or not torch.equal(left, right) or left.unique().numel() != left.numel()
                or int((pairs >= 0).sum()) != 2 * left.numel()):
            raise ValueError("Expected exactly one left and right atlas ROI for each homologous pair.")
    partitions = benchmark_partitions(graphs, run)
    return train_classifier(
        name, partial(BrainGCN, edge_mode=edge_mode), partitions, run,
        objective=hacl_objective if hacl else None,
        experiment={"backbone": "gcn", "edge_mode": edge_mode, "hacl": hacl,
                    "hacl_weight": HACL_WEIGHT if hacl else 0.0, "hacl_norm_floor": HACL_NORM_FLOOR},
        diagnostics=hemisphere_diagnostics,
    )
