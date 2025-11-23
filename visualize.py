"""
Visualization utilities for graph neural network analysis.

Generates three types of visualizations:
1. t-SNE/PCA embedding plots of node embeddings
2. Confusion matrix on test set predictions
3. NetworkX graph with node classification results

Supports GCN, GraphSAGE, and MLP models.
"""

import argparse
import os
from pathlib import Path
from typing import Tuple, Optional, Dict, Any

import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import networkx as nx
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

from gcn_cora.data import load_dataset
from gcn_cora.models import GCN, MLP, GraphSAGE
from gcn_cora.utils import ensure_dir, clean_outputs


class ModelFactory:
    """Factory for creating different model types."""
    
    @staticmethod
    def create(cfg: Dict[str, Any], input_dim: int, num_classes: int) -> torch.nn.Module:
        """Create model based on configuration."""
        model_type = cfg.get("model_type", "gcn").lower()
        hidden_dim = cfg["hidden_dim"]
        dropout = cfg["dropout"]
        
        if model_type == "mlp":
            return MLP(input_dim, hidden_dim, num_classes, dropout=dropout)
        elif model_type == "graphsage":
            aggr = cfg.get("graphsage_aggr", "mean")
            return GraphSAGE(input_dim, hidden_dim, num_classes, dropout=dropout, aggr=aggr)
        elif model_type == "gcn":
            return GCN(input_dim, hidden_dim, num_classes, dropout=dropout)
        else:
            raise ValueError(f"Unknown model type: {model_type}")


class EmbeddingExtractor:
    """Extract hidden embeddings from trained models."""
    
    @staticmethod
    def extract(model: torch.nn.Module, data: Any, device: torch.device) -> np.ndarray:
        """
        Extract embeddings after first layer.
        
        Args:
            model: Trained PyTorch model
            data: Graph data object
            device: Torch device
            
        Returns:
            numpy array of embeddings (num_nodes x hidden_dim)
        """
        model.eval()
        with torch.no_grad():
            if hasattr(model, "conv1"):
                # GCN or GraphSAGE: compute conv1 + ReLU
                x = model.conv1(data.x, data.edge_index)
                x = torch.relu(x)
            else:
                # MLP: hidden layer
                x = model.fc1(data.x)
                x = torch.relu(x)
        return x.cpu().numpy()


class Visualizer:
    """Handles all visualization tasks."""
    
    def __init__(self, output_dir: str = "outputs/figures"):
        self.output_dir = Path(output_dir)
        ensure_dir(str(self.output_dir))
    
    def plot_embeddings(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        model_name: str,
        method: str = "tsne"
    ) -> None:
        """
        Plot 2D reduction of embeddings colored by true class.
        
        Args:
            embeddings: Node embeddings (num_nodes x hidden_dim)
            labels: True class labels
            model_name: Model type for filename
            method: Dimensionality reduction method ('tsne' or 'pca')
        """
        # Reduce to 2D
        reduced = self._reduce_dimensions(embeddings, method)
        
        # Create plot
        fig, ax = plt.subplots(figsize=(8, 6))
        num_classes = int(labels.max()) + 1
        
        for class_id in range(num_classes):
            mask = labels == class_id
            ax.scatter(
                reduced[mask, 0],
                reduced[mask, 1],
                label=f"Class {class_id}",
                s=18,
                alpha=0.7
            )
        
        ax.legend(title="True class", bbox_to_anchor=(1.05, 1), loc="upper left")
        ax.set_title(f"2D Node Embeddings ({method.upper()})")
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save
        outpath = self.output_dir / f"embeddings_{model_name}_{method}.png"
        plt.savefig(outpath, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved embedding plot to {outpath}")
    
    def _reduce_dimensions(self, embeddings: np.ndarray, method: str) -> np.ndarray:
        """Reduce embeddings to 2D using specified method."""
        if method == "pca":
            return PCA(n_components=2, random_state=42).fit_transform(embeddings)
        else:
            # Adaptive perplexity for t-SNE
            n_samples = embeddings.shape[0]
            perplexity = min(30, max(2, n_samples - 1))
            return TSNE(
                n_components=2,
                random_state=42,
                perplexity=perplexity
            ).fit_transform(embeddings)
    
    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str
    ) -> None:
        """
        Plot confusion matrix for test set predictions.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Model type for filename
        """
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(cmap="viridis", colorbar=True, ax=ax)
        ax.set_title("Confusion Matrix (Test Set)")
        
        plt.tight_layout()
        
        # Save
        outpath = self.output_dir / f"confusion_matrix_{model_name}.png"
        plt.savefig(outpath, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved confusion matrix to {outpath}")
    
    def plot_graph_accuracy(
        self,
        data: Any,
        predictions: np.ndarray,
        model_name: str
    ) -> None:
        """
        Visualize graph with node classification results.
        
        Node properties:
        - Face color: True class
        - Border color: Correctness (green=correct, red=incorrect)
        - Size: Larger for test nodes
        - Labels: Node ID and predictions (small graphs only)
        
        Args:
            data: Graph data object
            predictions: Predicted class labels
            model_name: Model type for filename
        """
        # Build NetworkX graph
        G = self._build_graph(data)
        
        # Extract node properties
        true_labels = data.y.cpu().numpy()
        num_nodes = data.num_nodes
        num_classes = int(true_labels.max()) + 1
        
        # Determine correctness
        correct = (predictions == true_labels)
        
        # Get test mask
        test_mask = self._get_test_mask(data, num_nodes)
        
        # Configure visual properties
        node_props = self._configure_node_properties(
            num_nodes, num_classes, true_labels, predictions, correct, test_mask
        )
        
        # Create visualization
        self._render_graph(G, node_props, num_classes, model_name)
    
    def _build_graph(self, data: Any) -> nx.Graph:
        """Build undirected NetworkX graph from data."""
        edge_index = data.edge_index.cpu().numpy()
        G = nx.Graph()
        G.add_nodes_from(range(data.num_nodes))
        edges = list(zip(edge_index[0], edge_index[1]))
        G.add_edges_from(edges)
        return G
    
    def _get_test_mask(self, data: Any, num_nodes: int) -> np.ndarray:
        """Extract test mask from data."""
        test_mask = getattr(data, "test_mask", None)
        if test_mask is not None:
            return test_mask.cpu().numpy().astype(bool)
        return np.zeros(num_nodes, dtype=bool)
    
    def _configure_node_properties(
        self,
        num_nodes: int,
        num_classes: int,
        true_labels: np.ndarray,
        predictions: np.ndarray,
        correct: np.ndarray,
        test_mask: np.ndarray
    ) -> Dict[str, Any]:
        """Configure visual properties for nodes."""
        # Color map for classes
        cmap = plt.colormaps.get_cmap("tab10").resampled(num_classes)
        
        # Node face colors = true class
        face_colors = [cmap(int(true_labels[i])) for i in range(num_nodes)]
        
        # Node border colors = correctness
        border_colors = ["green" if correct[i] else "red" for i in range(num_nodes)]
        
        # Node sizes: adaptive based on graph size
        base_size, test_size = (500, 800) if num_nodes <= 100 else (60, 100)
        sizes = [test_size if test_mask[i] else base_size for i in range(num_nodes)]
        
        # Node labels (for small graphs only)
        labels = None
        if num_nodes <= 40:
            labels = {
                i: f"{i}\nT:{int(true_labels[i])} P:{int(predictions[i])}"
                for i in range(num_nodes)
            }
        
        return {
            "cmap": cmap,
            "face_colors": face_colors,
            "border_colors": border_colors,
            "sizes": sizes,
            "labels": labels,
        }
    
    def _render_graph(
        self,
        G: nx.Graph,
        node_props: Dict[str, Any],
        num_classes: int,
        model_name: str
    ) -> None:
        """Render and save graph visualization."""
        num_nodes = G.number_of_nodes()
        
        # Layout
        k = 0.7 if num_nodes <= 50 else None
        pos = nx.spring_layout(G, seed=42, k=k)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Draw nodes
        nx.draw_networkx_nodes(
            G, pos,
            node_size=node_props["sizes"],
            node_color=node_props["face_colors"],
            edgecolors=node_props["border_colors"],
            linewidths=2.0,
            ax=ax
        )
        
        # Draw edges
        nx.draw_networkx_edges(G, pos, alpha=0.25, ax=ax)
        
        # Draw labels (if applicable)
        if node_props["labels"]:
            nx.draw_networkx_labels(G, pos, node_props["labels"], font_size=8, ax=ax)
        
        ax.axis("off")
        ax.set_title(
            "Graph Node Classification Results\n"
            "Face color = True class | Border = Correctness (red=wrong) | Size = Test nodes",
            fontsize=12,
            pad=20
        )
        
        # Add legend
        legend_handles = self._create_legend(node_props["cmap"], num_classes)
        ax.legend(
            handles=legend_handles,
            bbox_to_anchor=(1.05, 1),
            loc="upper left",
            title="Legend",
            frameon=True
        )
        
        plt.tight_layout()
        
        # Save
        outpath = self.output_dir / f"graph_accuracy_{model_name}.png"
        plt.savefig(outpath, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved graph accuracy plot to {outpath}")
    
    def _create_legend(self, cmap, num_classes: int) -> list:
        """Create legend handles for graph visualization."""
        # Class patches
        class_patches = [
            mpatches.Patch(color=cmap(c), label=f"Class {c}")
            for c in range(num_classes)
        ]
        
        # Correctness indicators
        correct_handle = Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor="lightgray", markeredgecolor="green",
            markersize=8, linewidth=0, label="Correct"
        )
        incorrect_handle = Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor="lightgray", markeredgecolor="red",
            markersize=8, linewidth=0, label="Incorrect"
        )
        
        # Test node indicator
        test_handle = Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor="lightgray", markeredgecolor="green",
            markersize=10, linewidth=0, label="Test node"
        )
        
        return class_patches + [correct_handle, incorrect_handle, test_handle]


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_device(cfg: Dict[str, Any]) -> torch.device:
    """Get torch device from config."""
    device_name = cfg.get("device", "cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    return torch.device(device_name)


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Visualize GNN model embeddings and predictions"
    )
    parser.add_argument(
        "--model_path",
        required=True,
        help="Path to trained model checkpoint"
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--model_type",
        default=None,
        choices=["gcn", "graphsage", "mlp"],
        help="Override config model_type"
    )
    parser.add_argument(
        "--embed_method",
        default="tsne",
        choices=["tsne", "pca"],
        help="Dimensionality reduction method"
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Clean outputs before running"
    )
    parser.add_argument(
        "--clean_images",
        action="store_true",
        help="Also remove existing figures"
    )
    return parser.parse_args()


def main():
    """Main visualization pipeline."""
    # Parse arguments
    args = parse_arguments()
    
    # Clean outputs if requested
    if args.clean:
        clean_outputs(clean_images=args.clean_images)
    
    # Load configuration
    cfg = load_config(args.config)
    if args.model_type:
        cfg["model_type"] = args.model_type
    
    # Setup device
    device = get_device(cfg)
    model_name = cfg.get("model_type", "gcn").lower()
    print(f"Device: {device}")
    print(f"Model: {model_name}")
    
    # Load dataset
    data = load_dataset(
        dataset=cfg.get("dataset", "cora"),
        root=cfg.get("root", "data/Cora"),
        normalize_features=cfg.get("normalize_features", True)
    )
    data = data.to(device)
    
    # Build and load model
    input_dim = data.num_node_features
    num_classes = int(data.y.max().item()) + 1
    
    model = ModelFactory.create(cfg, input_dim, num_classes).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    
    print(f"Loaded model from {args.model_path}")
    
    # Extract embeddings
    extractor = EmbeddingExtractor()
    embeddings = extractor.extract(model, data, device)
    labels = data.y.cpu().numpy()
    
    # Generate predictions
    with torch.no_grad():
        logits = model(data)
        predictions = logits.argmax(dim=1).cpu().numpy()
    
    # Create visualizations
    visualizer = Visualizer()
    
    print("\nGenerating visualizations...")
    
    # 1. Embedding plot
    visualizer.plot_embeddings(embeddings, labels, model_name, args.embed_method)
    
    # 2. Confusion matrix (test set only)
    test_mask = data.test_mask.cpu().numpy().astype(bool)
    visualizer.plot_confusion_matrix(labels[test_mask], predictions[test_mask], model_name)
    
    # 3. Graph accuracy visualization
    visualizer.plot_graph_accuracy(data, predictions, model_name)
    
    print("\n✓ All visualizations complete!")


if __name__ == "__main__":
    main()