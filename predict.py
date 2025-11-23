"""
Prediction script for trained graph neural network models.

This module provides functionality to load trained models and generate predictions
for node classification tasks. Supports prediction on specific nodes or all test nodes.

Usage examples:
    python predict.py --model_path outputs/checkpoints/best_model.pt
    python predict.py --model_path outputs/checkpoints/best_model.pt --model_type graphsage
    python predict.py --model_path outputs/checkpoints/best_model.pt --nodes 0 5 10 15
"""

import argparse
import os
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import yaml
import torch
import numpy as np

from gcn_cora.data import load_dataset
from gcn_cora.models import GCN, MLP, GraphSAGE


class ConfigLoader:
    """Handles configuration loading and command-line overrides."""
    
    @staticmethod
    def load(config_path: str) -> Dict[str, Any]:
        """
        Load configuration from YAML file.
        
        Args:
            config_path: Path to configuration file
            
        Returns:
            Configuration dictionary
        """
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    
    @staticmethod
    def apply_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
        """
        Apply command-line argument overrides to configuration.
        
        Args:
            cfg: Base configuration dictionary
            args: Command-line arguments
            
        Returns:
            Updated configuration dictionary
        """
        if args.model_type is not None:
            cfg["model_type"] = args.model_type
        return cfg


class ModelFactory:
    """Factory for creating different model architectures."""
    
    @staticmethod
    def create(
        cfg: Dict[str, Any],
        input_dim: int,
        num_classes: int
    ) -> torch.nn.Module:
        """
        Create model based on configuration.
        
        Args:
            cfg: Configuration dictionary
            input_dim: Input feature dimension
            num_classes: Number of output classes
            
        Returns:
            PyTorch model instance
            
        Raises:
            ValueError: If model_type is not recognized
        """
        model_type = cfg.get("model_type", "gcn").lower()
        hidden_dim = cfg["hidden_dim"]
        dropout = cfg["dropout"]
        
        if model_type == "mlp":
            return MLP(input_dim, hidden_dim, num_classes, dropout=dropout)
        elif model_type == "graphsage":
            aggr = cfg.get("graphsage_aggr", "mean")
            return GraphSAGE(
                input_dim, hidden_dim, num_classes,
                dropout=dropout, aggr=aggr
            )
        elif model_type == "gcn":
            return GCN(input_dim, hidden_dim, num_classes, dropout=dropout)
        else:
            raise ValueError(f"Unknown model type: {model_type}")


class ModelLoader:
    """Handles loading trained model checkpoints."""
    
    @staticmethod
    def load(
        model: torch.nn.Module,
        model_path: str,
        device: torch.device
    ) -> torch.nn.Module:
        """
        Load model weights from checkpoint.
        
        Args:
            model: Model instance to load weights into
            model_path: Path to model checkpoint
            device: Torch device
            
        Returns:
            Model with loaded weights
            
        Raises:
            FileNotFoundError: If model file doesn't exist
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        return model


class Predictor:
    """Handles model predictions and output formatting."""
    
    def __init__(
        self,
        model: torch.nn.Module,
        data: Any,
        device: torch.device
    ):
        """
        Initialize predictor.
        
        Args:
            model: Trained PyTorch model
            data: Graph data object
            device: Torch device
        """
        self.model = model
        self.data = data
        self.device = device
        self._predictions = None
    
    @torch.no_grad()
    def predict(self) -> np.ndarray:
        """
        Generate predictions for all nodes.
        
        Returns:
            Array of predicted class labels
        """
        if self._predictions is None:
            self.model.eval()
            out = self.model(self.data)
            self._predictions = out.argmax(dim=1).cpu().numpy()
        return self._predictions
    
    def get_prediction(self, node_idx: int) -> Tuple[int, int]:
        """
        Get prediction for a specific node.
        
        Args:
            node_idx: Index of the node
            
        Returns:
            Tuple of (predicted_class, true_class)
        """
        predictions = self.predict()
        pred_class = int(predictions[node_idx])
        true_class = int(self.data.y[node_idx].item())
        return pred_class, true_class
    
    def get_test_nodes(self) -> List[int]:
        """
        Get indices of all test nodes.
        
        Returns:
            List of test node indices
        """
        test_mask = self.data.test_mask.cpu().numpy()
        return [i for i, m in enumerate(test_mask) if m]
    
    def get_predictions_for_nodes(self, node_indices: List[int]) -> List[Tuple[int, int, int]]:
        """
        Get predictions for multiple nodes.
        
        Args:
            node_indices: List of node indices
            
        Returns:
            List of tuples: (node_idx, predicted_class, true_class)
        """
        results = []
        for idx in node_indices:
            pred_class, true_class = self.get_prediction(idx)
            results.append((idx, pred_class, true_class))
        return results


class OutputFormatter:
    """Formats and displays prediction results."""
    
    @staticmethod
    def print_header(num_nodes: Optional[int] = None):
        """
        Print output header.
        
        Args:
            num_nodes: Number of nodes being predicted (optional)
        """
        print(f"\n{'='*60}")
        print("Prediction Results")
        print(f"{'='*60}")
        if num_nodes is not None:
            print(f"Number of nodes: {num_nodes}")
        print(f"{'='*60}\n")
    
    @staticmethod
    def print_single_node(node_idx: int, pred_class: int, true_class: int):
        """
        Print prediction for a single node.
        
        Args:
            node_idx: Node index
            pred_class: Predicted class
            true_class: True class
        """
        match_indicator = "✓" if pred_class == true_class else "✗"
        print(
            f"Node {node_idx:4d}: "
            f"Predicted = {pred_class} | "
            f"True = {true_class} | "
            f"{match_indicator}"
        )
    
    @staticmethod
    def print_tabular(results: List[Tuple[int, int, int]]):
        """
        Print predictions in tabular format.
        
        Args:
            results: List of (node_idx, pred_class, true_class) tuples
        """
        # Header
        print(f"{'Node ID':<10} {'Predicted':<12} {'True':<12} {'Match':<8}")
        print(f"{'-'*10} {'-'*12} {'-'*12} {'-'*8}")
        
        # Results
        correct = 0
        for node_idx, pred_class, true_class in results:
            match = pred_class == true_class
            match_str = "✓" if match else "✗"
            if match:
                correct += 1
            
            print(
                f"{node_idx:<10} {pred_class:<12} {true_class:<12} {match_str:<8}"
            )
        
        # Summary
        total = len(results)
        accuracy = (correct / total * 100) if total > 0 else 0
        print(f"\n{'-'*44}")
        print(f"Accuracy: {correct}/{total} ({accuracy:.2f}%)")
        print(f"{'-'*44}\n")
    
    @staticmethod
    def print_detailed_nodes(results: List[Tuple[int, int, int]]):
        """
        Print detailed predictions for specific nodes.
        
        Args:
            results: List of (node_idx, pred_class, true_class) tuples
        """
        print(f"{'='*60}")
        print(f"Predictions for {len(results)} specific node(s)")
        print(f"{'='*60}\n")
        
        for node_idx, pred_class, true_class in results:
            OutputFormatter.print_single_node(node_idx, pred_class, true_class)
        
        print(f"\n{'='*60}\n")


class PredictionPipeline:
    """High-level prediction pipeline orchestrator."""
    
    def __init__(self, config_path: str, args: argparse.Namespace):
        """
        Initialize prediction pipeline.
        
        Args:
            config_path: Path to configuration file
            args: Command-line arguments
        """
        self.args = args
        self.cfg = self._load_and_configure(config_path, args)
        self.device = self._setup_device()
    
    def _load_and_configure(
        self,
        config_path: str,
        args: argparse.Namespace
    ) -> Dict[str, Any]:
        """Load configuration and apply overrides."""
        cfg = ConfigLoader.load(config_path)
        cfg = ConfigLoader.apply_overrides(cfg, args)
        return cfg
    
    def _setup_device(self) -> torch.device:
        """Setup computing device."""
        device_name = self.cfg.get("device", "cuda")
        if device_name == "cuda" and not torch.cuda.is_available():
            device_name = "cpu"
        return torch.device(device_name)
    
    def _print_config(self):
        """Print pipeline configuration."""
        print(f"\n{'='*60}")
        print("Prediction Configuration")
        print(f"{'='*60}")
        print(f"Device:      {self.device}")
        print(f"Model Type:  {self.cfg.get('model_type', 'gcn')}")
        print(f"Model Path:  {self.args.model_path}")
        print(f"Dataset:     {self.cfg.get('dataset', 'cora')}")
        print(f"{'='*60}\n")
    
    def _load_data(self) -> Any:
        """Load and prepare dataset."""
        data = load_dataset(
            dataset=self.cfg.get("dataset", "cora"),
            root=self.cfg.get("root", "data/Cora"),
            normalize_features=self.cfg.get("normalize_features", True)
        )
        return data.to(self.device)
    
    def _create_and_load_model(self, data: Any) -> torch.nn.Module:
        """Create model and load weights."""
        input_dim = data.num_node_features
        num_classes = int(data.y.max().item()) + 1
        
        # Create model
        model = ModelFactory.create(self.cfg, input_dim, num_classes)
        model = model.to(self.device)
        
        # Load weights
        model = ModelLoader.load(model, self.args.model_path, self.device)
        
        return model
    
    def _determine_target_nodes(self, predictor: Predictor) -> List[int]:
        """
        Determine which nodes to predict on.
        
        Args:
            predictor: Predictor instance
            
        Returns:
            List of node indices to predict
        """
        if self.args.nodes:
            # User specified nodes
            return self.args.nodes
        else:
            # Default: all test nodes
            return predictor.get_test_nodes()
    
    def run(self):
        """Execute the prediction pipeline."""
        # Print configuration
        self._print_config()
        
        # Load data
        print("Loading dataset...")
        data = self._load_data()
        print(f"✓ Dataset loaded: {data.num_nodes} nodes, {data.num_edges} edges\n")
        
        # Create and load model
        print("Loading model...")
        model = self._create_and_load_model(data)
        print(f"✓ Model loaded from {self.args.model_path}\n")
        
        # Create predictor
        predictor = Predictor(model, data, self.device)
        
        # Determine target nodes
        target_nodes = self._determine_target_nodes(predictor)
        
        # Generate predictions
        print("Generating predictions...")
        results = predictor.get_predictions_for_nodes(target_nodes)
        print(f"✓ Predictions generated for {len(results)} nodes\n")
        
        # Format and display output
        formatter = OutputFormatter()
        
        if self.args.nodes:
            # User specified nodes - detailed output
            formatter.print_detailed_nodes(results)
        else:
            # Test nodes - tabular output
            formatter.print_header(num_nodes=len(results))
            formatter.print_tabular(results)
        
        print("✓ Prediction pipeline completed successfully!")


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate predictions using trained graph neural network models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to trained model checkpoint"
    )
    
    # Configuration
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file"
    )
    
    # Model override
    parser.add_argument(
        "--model_type",
        type=str,
        default=None,
        choices=["gcn", "graphsage", "mlp"],
        help="Override config model_type"
    )
    
    # Prediction targets
    parser.add_argument(
        "--nodes",
        nargs="*",
        type=int,
        default=None,
        help="Specific node indices to predict. If not provided, predicts all test nodes."
    )
    
    return parser.parse_args()


def main():
    """Main entry point for prediction script."""
    # Parse arguments
    args = parse_arguments()
    
    # Run prediction pipeline
    pipeline = PredictionPipeline(args.config, args)
    pipeline.run()


if __name__ == "__main__":
    main()