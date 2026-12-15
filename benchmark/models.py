"""Model definitions used by the notebook experiments."""

import torch
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, global_max_pool, global_mean_pool


class RegionalMLP(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.layers = nn.Sequential(
            nn.Linear(len(mean), 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 2),
        )

    def forward(self, data):
        regions = data.x.reshape(data.num_graphs, -1)
        return self.layers((regions - self.mean) / self.scale)


class RegionalSummaryMLP(nn.Module):
    def __init__(self, feature_count):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(feature_count, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, data):
        return self.layers(data.graph_features)


class TopologicalEdgeReweighting(nn.Module):
    """Learn symmetric positive multipliers of the atlas-distance edge weights."""

    def __init__(self, in_channels):
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(2 * in_channels + 1, 32), nn.ReLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)

    def forward(self, x, edge_index, edge_weight):
        source, target = x[edge_index[0]], x[edge_index[1]]
        features = torch.cat((source + target, (source - target).abs(), edge_weight[:, None]), dim=1)
        multiplier = 2 * self.scorer(features).squeeze(1).sigmoid()
        return edge_weight * multiplier


class BrainGCN(nn.Module):
    def __init__(self, in_channels=1, graph_features=0, dropout=0.5, *, edge_mode="fixed"):
        super().__init__()
        if edge_mode not in {"fixed", "term", "uniform", "self_only"}:
            raise ValueError(f"Unknown edge mode: {edge_mode}")
        self.edge_mode = edge_mode
        self.convs = nn.ModuleList([
            GCNConv(in_channels, 64), GCNConv(64, 64), GCNConv(64, 64),
        ])
        self.norms = nn.ModuleList([nn.BatchNorm1d(64) for _ in self.convs])
        self.dropout = nn.Dropout(dropout)
        self.feature_branch = None
        if graph_features:
            self.feature_branch = nn.Sequential(nn.Linear(graph_features, 32), nn.ReLU())
        self.classifier = nn.Linear(128 + (32 if graph_features else 0), 2)
        # Initialize TERM without advancing the backbone's CPU dropout stream.
        with torch.random.fork_rng(devices=[]):
            self.edge_reweighting = TopologicalEdgeReweighting(in_channels) if edge_mode == "term" else None
        if edge_mode == "uniform":
            self.edge_scale = nn.Parameter(torch.zeros(()))

    def forward(self, data):
        logits, _ = self.forward_with_embeddings(data)
        return logits

    def forward_with_embeddings(self, data):
        x = data.x
        edge_index, weights = data.edge_index, data.edge_attr.reshape(-1)
        if self.edge_reweighting is not None:
            weights = self.edge_reweighting(x, edge_index, weights)
        elif self.edge_mode == "uniform":
            weights = weights * (2 * self.edge_scale.sigmoid())
        elif self.edge_mode == "self_only":
            edge_index, weights = edge_index[:, :0], weights[:0]
        for conv, norm in zip(self.convs, self.norms):
            node_embeddings = norm(conv(x, edge_index, edge_weight=weights))
            x = self.dropout(node_embeddings.relu())
        embedding = torch.cat([global_mean_pool(x, data.batch), global_max_pool(x, data.batch)], dim=1)
        if self.feature_branch is not None:
            embedding = torch.cat([embedding, self.feature_branch(data.graph_features)], dim=1)
        return self.classifier(embedding), node_embeddings


class BrainGAT(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = GATConv(1, 64, heads=4, dropout=0.5, edge_dim=1, fill_value=1.0)
        self.conv2 = GATConv(256, 64, dropout=0.5, edge_dim=1, fill_value=1.0)
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Linear(64, 2)

    def forward(self, data):
        x = self.conv1(data.x, data.edge_index, edge_attr=data.edge_attr)
        x = self.dropout(torch.nn.functional.elu(x))
        x = self.conv2(x, data.edge_index, edge_attr=data.edge_attr)
        return self.classifier(global_mean_pool(torch.nn.functional.elu(x), data.batch))
