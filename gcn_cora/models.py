# gcn_cora/models.py
"""
Model definitions: 2-layer GCN, GraphSAGE, and an optional 2-layer MLP baseline.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv


class GCN(nn.Module):
    """
    Two-layer GCN (Kipf & Welling style).
    Produces log-probabilities (log_softmax) suitable for NLL loss.
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.5):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, num_classes)
        self.dropout = dropout

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)


class GraphSAGE(nn.Module):
    """
    Two-layer GraphSAGE (mean aggregator) implemented with SAGEConv.
    Produces log-probabilities (log_softmax) suitable for NLL loss.
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.5, aggr: str = "mean"):
        """
        aggr: aggregation type, commonly 'mean', 'max' or 'sum' depending on PyG version support.
        """
        super().__init__()
        self.conv1 = SAGEConv(input_dim, hidden_dim, aggr=aggr)
        self.conv2 = SAGEConv(hidden_dim, num_classes, aggr=aggr)
        self.dropout = dropout

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)


class MLP(nn.Module):
    """
    Simple 2-layer MLP baseline that ignores graph structure.
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.5):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.dropout = dropout

    def forward(self, data):
        x = data.x
        x = self.fc1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)
