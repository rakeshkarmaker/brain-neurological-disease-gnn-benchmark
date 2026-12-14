"""Matched TERM and HACL experiments on the OASIS-1 atlas graphs."""

from functools import partial

import torch
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool

from benchmark.evaluation import benchmark_partitions
from benchmark.models import BrainGCN
from benchmark.training import load_graphs, train_classifier

ABLATION_MODELS = {
    "ablation_baseline": (False, False, "Matched GCN"),
    "ablation_term": (True, False, "GCN + TERM"),
    "ablation_hacl": (False, True, "GCN + HACL"),
    "ablation_term_hacl": (True, True, "GCN + TERM + HACL"),
}
HACL_WEIGHT = 0.3


def hemisphere_loss(embeddings, batch, hemisphere, labels):
    left, right = hemisphere == 0, hemisphere == 1
    n_graphs = labels.numel()
    left_mean = global_mean_pool(embeddings[left], batch[left], size=n_graphs)
    right_mean = global_mean_pool(embeddings[right], batch[right], size=n_graphs)
    similarity = F.cosine_similarity(left_mean, right_mean, dim=1)
    penalty = torch.where(labels == 0, (1 - similarity).square(), similarity.abs())
    return penalty.mean()


def hacl_objective(model, batch, criterion):
    logits, embeddings = model.forward_with_embeddings(batch)
    auxiliary = hemisphere_loss(embeddings, batch.batch, batch.hemisphere, batch.y)
    return criterion(logits, batch.y) + HACL_WEIGHT * auxiliary


def run_ablation(run, name):
    if not run.includes_ablations:
        raise ValueError("Start an extended OASIS-1 run in 00_setup.ipynb for the 07 notebooks.")
    term, hacl, _ = ABLATION_MODELS[name]
    graphs = load_graphs(run)
    if any("hemisphere" not in graph or graph.hemisphere.shape != (graph.num_nodes,)
           or not (graph.hemisphere == 0).any() or not (graph.hemisphere == 1).any()
           for graph in graphs):
        raise ValueError("Run 02_Graph_Construction.ipynb to generate graphs with both hemispheres.")
    partitions = benchmark_partitions(graphs, run)
    return train_classifier(
        name, partial(BrainGCN, term=term), partitions, run,
        objective=hacl_objective if hacl else None,
        experiment={"backbone": "gcn", "term": term, "hacl": hacl,
                    "hacl_weight": HACL_WEIGHT if hacl else 0.0},
    )
