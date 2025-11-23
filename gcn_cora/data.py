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
