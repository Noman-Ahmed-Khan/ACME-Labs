# gcn_cora/data.py
"""
Data loading utilities for the Cora dataset using PyTorch Geometric.
Returns a single Data object (dataset[0]) from Planetoid.
"""

from typing import Tuple
import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.data import Data
import os


def load_cora(root: str = "data/Cora", normalize_features: bool = True) -> Data:
    """
    Download and load the Cora Planetoid dataset, returning the Data object.

    Args:
        root: path where dataset is stored/downloaded.
        normalize_features: if True, row-normalize feature vectors.

    Returns:
        data: torch_geometric.data.Data object
    """
    root = os.path.expanduser(root)
    dataset = Planetoid(root=root, name="Cora")
    data = dataset[0]

    # Optionally normalize features (row-normalize)
    if normalize_features:
        # handle sparse vs dense features: Planetoid gives dense tensor
        x = data.x
        row_sum = x.sum(dim=1, keepdim=True).clamp(min=1.0)
        data.x = x / row_sum

    return data


def load_toy_graph() -> Data:
    """
    Create an expanded toy graph to understand node predictions.
    
    Example:
      - 20 nodes
      - 2 classes (0 and 1)
      - Two main clusters with bridge connections
    """

    # 20 nodes, each with 2D features
    # Some nodes have misleading features to create challenging predictions
    x = torch.tensor([
        # Class 0 cluster (nodes 0-9)
        [1.0, 0.5],    # node 0
        [0.9, 0.6],    # node 1
        [1.1, 0.4],    # node 2
        [0.95, 0.55],  # node 3
        [1.05, 0.45],  # node 4
        [0.85, 0.65],  # node 5
        [1.15, 0.35],  # node 6
        [-0.05, 0.95], # node 7 - MISLEADING: has class 1 features but is class 0
        [1.08, 0.48],  # node 8
        [0.1, 1.05],   # node 9 - MISLEADING: has class 1 features but is class 0
        
        # Class 1 cluster (nodes 10-19)
        [0.0, 1.0],    # node 10
        [0.95, 0.52],  # node 11 - MISLEADING: has class 0 features but is class 1
        [0.1, 1.1],    # node 12
        [-0.05, 0.95], # node 13
        [0.05, 1.05],  # node 14
        [1.08, 0.45],  # node 15 - MISLEADING: has class 0 features but is class 1
        [0.15, 1.15],  # node 16
        [-0.12, 0.92], # node 17
        [0.08, 0.98],  # node 18
        [-0.08, 1.02], # node 19
    ], dtype=torch.float)

    # Undirected edges: two clusters + bridge connections
    edges = [
        # Class 0 cluster
        (0, 1), (0, 2), (0, 3), (0, 4), (0, 5),
        (1, 2), (2, 3), (3, 4), (4, 5),
        (1, 3), (2, 4), (3, 5),
        (5, 6), (6, 7), (7, 8), (8, 9),
        (1, 7), (2, 6),
        
        # Class 1 cluster
        (10, 11), (10, 12), (10, 13), (10, 14),
        (11, 12), (12, 13), (13, 14),
        (11, 13), (12, 14),
        (14, 15), (15, 16), (16, 17), (17, 15),
        (13, 17), (16, 18), (18, 19), (19, 10),
        
        # Bridge edges between clusters
        (8, 16), (9, 17), (7, 18),
    ]

    # Make edges undirected
    edge_index = torch.tensor(
        [(u, v) for (u, v) in edges] + [(v, u) for (u, v) in edges],
        dtype=torch.long
    ).t().contiguous()

    # Labels: 0 for nodes 0-9, 1 for nodes 10-19
    y = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.long)

    num_nodes = x.size(0)

    # Train/val/test masks: train on 12 nodes, val on 4, test on 4
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask   = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask  = torch.zeros(num_nodes, dtype=torch.bool)

    train_mask[0] = True   # class 0
    train_mask[1] = True   # class 0
    train_mask[2] = True   # class 0
    train_mask[3] = True   # class 0
    train_mask[4] = True   # class 0
    train_mask[5] = True   # class 0
    train_mask[10] = True  # class 1
    train_mask[11] = True  # class 1
    train_mask[12] = True  # class 1
    train_mask[13] = True  # class 1
    train_mask[14] = True  # class 1
    train_mask[15] = True  # class 1

    val_mask[6] = True     # class 0
    val_mask[7] = True     # class 0
    val_mask[16] = True    # class 1
    val_mask[17] = True    # class 1

    test_mask[8] = True    # class 0
    test_mask[9] = True    # class 0
    test_mask[18] = True   # class 1
    test_mask[19] = True   # class 1

    data = Data(
        x=x,
        edge_index=edge_index,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )

    return data
def load_dataset(dataset: str = "cora", root: str = "data/Cora", normalize_features: bool = True) -> Data:
    dataset = dataset.lower()
    if dataset == "toy":
        data = load_toy_graph()
        # optional: normalize toy features too
        if normalize_features:
            x = data.x
            row_sum = x.sum(dim=1, keepdim=True).clamp(min=1.0)
            data.x = x / row_sum
        return data
    else:
        return load_cora(root=root, normalize_features=normalize_features)
