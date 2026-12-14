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


class BrainGCN(nn.Module):
    def __init__(self, in_channels=1, graph_features=0, dropout=0.5):
        super().__init__()
        self.convs = nn.ModuleList([
            GCNConv(in_channels, 64), GCNConv(64, 64), GCNConv(64, 64),
        ])
        self.norms = nn.ModuleList([nn.BatchNorm1d(64) for _ in self.convs])
        self.dropout = nn.Dropout(dropout)
        self.feature_branch = None
        if graph_features:
            self.feature_branch = nn.Sequential(nn.Linear(graph_features, 32), nn.ReLU())
        self.classifier = nn.Linear(128 + (32 if graph_features else 0), 2)

    def forward(self, data):
        x = data.x
        weights = data.edge_attr.reshape(-1)
        for conv, norm in zip(self.convs, self.norms):
            x = self.dropout(norm(conv(x, data.edge_index, edge_weight=weights)).relu())
        embedding = torch.cat([global_mean_pool(x, data.batch), global_max_pool(x, data.batch)], dim=1)
        if self.feature_branch is not None:
            embedding = torch.cat([embedding, self.feature_branch(data.graph_features)], dim=1)
        return self.classifier(embedding)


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
