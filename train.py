"""
Training script for GCN/GraphSAGE/MLP on graph datasets.

This module provides a clean object-oriented interface for training graph neural
networks with support for early stopping, model checkpointing, and detailed logging.

Usage examples:
    python train.py --config configs/config.yaml
    python train.py --config configs/config.yaml --model_type graphsage --epochs 300 --lr 0.01
    python train.py --config configs/config.yaml --clean
"""

import argparse
import os
from pathlib import Path
from typing import Dict, Any, Tuple

import yaml
import torch
import torch.nn.functional as F

from gcn_cora.data import load_dataset
from gcn_cora.models import GCN, MLP, GraphSAGE
from gcn_cora.utils import set_seed, accuracy, ensure_dir, clean_outputs


class ConfigLoader:
    """Handles configuration loading and command-line overrides."""
    
    @staticmethod
    def load(config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    
    @staticmethod
    def apply_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
        """Apply command-line argument overrides to configuration."""
        if args.model_type is not None:
            cfg["model_type"] = args.model_type
        if args.epochs is not None:
            cfg["epochs"] = args.epochs
        if args.lr is not None:
            cfg["lr"] = args.lr
        if args.save_model is not None:
            cfg["save_model"] = args.save_model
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


class TrainingMetrics:
    """Tracks training metrics and statistics."""
    
    def __init__(self):
        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.history = {
            "train_loss": [],
            "train_acc": [],
            "val_acc": []
        }
    
    def update(
        self,
        epoch: int,
        train_loss: float,
        train_acc: float,
        val_acc: float
    ) -> bool:
        """
        Update metrics and check if validation accuracy improved.
        
        Args:
            epoch: Current epoch number
            train_loss: Training loss
            train_acc: Training accuracy
            val_acc: Validation accuracy
            
        Returns:
            True if validation accuracy improved, False otherwise
        """
        self.history["train_loss"].append(train_loss)
        self.history["train_acc"].append(train_acc)
        self.history["val_acc"].append(val_acc)
        
        # Check for improvement (with small epsilon to handle floating point)
        if val_acc > self.best_val_acc + 1e-12:
            self.best_val_acc = val_acc
            self.best_epoch = epoch
            return True
        return False
    
    def get_summary(self) -> Dict[str, float]:
        """Get summary of best metrics."""
        return {
            "best_val_acc": self.best_val_acc,
            "best_epoch": self.best_epoch
        }


class EarlyStopping:
    """Implements early stopping logic."""
    
    def __init__(self, patience: int = 20):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping
        """
        self.patience = patience
        self.best_epoch = 0
    
    def should_stop(self, current_epoch: int) -> bool:
        """
        Check if training should stop.
        
        Args:
            current_epoch: Current epoch number
            
        Returns:
            True if should stop, False otherwise
        """
        return (current_epoch - self.best_epoch) >= self.patience
    
    def update(self, epoch: int):
        """Update the best epoch counter."""
        self.best_epoch = epoch


class ModelCheckpoint:
    """Handles model checkpointing."""
    
    def __init__(self, save_path: str):
        """
        Initialize checkpoint handler.
        
        Args:
            save_path: Path to save model checkpoints
        """
        self.save_path = Path(save_path)
        ensure_dir(str(self.save_path.parent))
    
    def save(self, model: torch.nn.Module):
        """Save model state dict."""
        torch.save(model.state_dict(), self.save_path)
    
    def load(self, model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
        """Load model state dict."""
        model.load_state_dict(torch.load(self.save_path, map_location=device))
        return model


class Trainer:
    """Main training orchestrator."""
    
    def __init__(
        self,
        model: torch.nn.Module,
        data: Any,
        optimizer: torch.optim.Optimizer,
        cfg: Dict[str, Any],
        device: torch.device
    ):
        """
        Initialize trainer.
        
        Args:
            model: PyTorch model to train
            data: Graph data object
            optimizer: PyTorch optimizer
            cfg: Configuration dictionary
            device: Torch device
        """
        self.model = model
        self.data = data
        self.optimizer = optimizer
        self.cfg = cfg
        self.device = device
        
        # Training components
        self.metrics = TrainingMetrics()
        self.early_stopping = EarlyStopping(patience=cfg.get("patience", 20))
        self.checkpoint = ModelCheckpoint(cfg.get("save_model", "outputs/checkpoints/best_model.pt"))
        
        # Training settings
        self.num_epochs = cfg["epochs"]
        self.log_interval = 10
    
    def train_epoch(self) -> float:
        """
        Train for one epoch.
        
        Returns:
            Training loss for the epoch
        """
        self.model.train()
        self.optimizer.zero_grad()
        
        # Forward pass
        out = self.model(self.data)
        loss = F.nll_loss(out[self.data.train_mask], self.data.y[self.data.train_mask])
        
        # Backward pass
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    @torch.no_grad()
    def evaluate(self) -> Tuple[float, float]:
        """
        Evaluate model on train and validation sets.
        
        Returns:
            Tuple of (train_accuracy, validation_accuracy)
        """
        self.model.eval()
        out = self.model(self.data)
        
        train_acc = accuracy(out, self.data.y, self.data.train_mask)
        val_acc = accuracy(out, self.data.y, self.data.val_mask)
        
        return train_acc, val_acc
    
    def log_progress(
        self,
        epoch: int,
        loss: float,
        train_acc: float,
        val_acc: float
    ):
        """Log training progress."""
        if epoch % self.log_interval == 0 or epoch == 1:
            print(
                f"Epoch {epoch:03d} | "
                f"Loss: {loss:.4f} | "
                f"Train Acc: {train_acc:.4f} | "
                f"Val Acc: {val_acc:.4f} | "
                f"Best Val: {self.metrics.best_val_acc:.4f} "
                f"(epoch {self.metrics.best_epoch})"
            )
    
    def train(self) -> Tuple[torch.nn.Module, Dict[str, Any]]:
        """
        Execute full training loop with early stopping.
        
        Returns:
            Tuple of (trained_model, training_statistics)
        """
        print(f"\n{'='*60}")
        print(f"Starting training for {self.num_epochs} epochs")
        print(f"{'='*60}\n")
        
        for epoch in range(1, self.num_epochs + 1):
            # Training step
            loss = self.train_epoch()
            
            # Evaluation step
            train_acc, val_acc = self.evaluate()
            
            # Update metrics
            improved = self.metrics.update(epoch, loss, train_acc, val_acc)
            
            # Save checkpoint if improved
            if improved:
                self.checkpoint.save(self.model)
                self.early_stopping.update(epoch)
            
            # Log progress
            self.log_progress(epoch, loss, train_acc, val_acc)
            
            # Check early stopping
            if self.early_stopping.should_stop(epoch):
                print(
                    f"\n{'='*60}\n"
                    f"Early stopping triggered!\n"
                    f"No improvement for {self.early_stopping.patience} epochs.\n"
                    f"Best validation accuracy: {self.metrics.best_val_acc:.4f} "
                    f"at epoch {self.metrics.best_epoch}\n"
                    f"{'='*60}\n"
                )
                break
        
        # Load best model
        self.model = self.checkpoint.load(self.model, self.device)
        
        # Final evaluation on test set
        test_acc = self._evaluate_test()
        
        # Print final results
        self._print_final_results(test_acc)
        
        # Prepare statistics
        stats = self.metrics.get_summary()
        stats["test_acc"] = test_acc
        
        return self.model, stats
    
    @torch.no_grad()
    def _evaluate_test(self) -> float:
        """Evaluate model on test set."""
        self.model.eval()
        out = self.model(self.data)
        return accuracy(out, self.data.y, self.data.test_mask)
    
    def _print_final_results(self, test_acc: float):
        """Print final training results."""
        print(
            f"\n{'='*60}\n"
            f"Training Complete!\n"
            f"{'='*60}\n"
            f"Best Validation Accuracy: {self.metrics.best_val_acc:.4f} "
            f"(epoch {self.metrics.best_epoch})\n"
            f"Test Accuracy:            {test_acc:.4f}\n"
            f"{'='*60}\n"
        )


class TrainingPipeline:
    """High-level training pipeline orchestrator."""
    
    def __init__(self, config_path: str, args: argparse.Namespace):
        """
        Initialize training pipeline.
        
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
    
    def _setup_reproducibility(self):
        """Setup random seeds for reproducibility."""
        seed = self.cfg.get("seed", 42)
        set_seed(seed)
    
    def _load_data(self) -> Any:
        """Load and prepare dataset."""
        data = load_dataset(
            dataset=self.cfg.get("dataset", "cora"),
            root=self.cfg.get("root", "data/Cora"),
            normalize_features=self.cfg.get("normalize_features", True)
        )
        return data.to(self.device)
    
    def _create_model(self, data: Any) -> torch.nn.Module:
        """Create and initialize model."""
        input_dim = data.num_node_features
        num_classes = int(data.y.max().item()) + 1
        
        model = ModelFactory.create(self.cfg, input_dim, num_classes)
        return model.to(self.device)
    
    def _create_optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        """Create optimizer."""
        return torch.optim.Adam(
            model.parameters(),
            lr=self.cfg.get("lr", 0.01),
            weight_decay=self.cfg.get("weight_decay", 5e-4)
        )
    
    def run(self) -> Tuple[torch.nn.Module, Dict[str, Any]]:
        """
        Execute the full training pipeline.
        
        Returns:
            Tuple of (trained_model, training_statistics)
        """
        # Setup
        self._setup_reproducibility()
        
        print(f"\n{'='*60}")
        print(f"Training Configuration")
        print(f"{'='*60}")
        print(f"Device:      {self.device}")
        print(f"Model:       {self.cfg.get('model_type', 'gcn')}")
        print(f"Dataset:     {self.cfg.get('dataset', 'cora')}")
        print(f"Epochs:      {self.cfg.get('epochs', 200)}")
        print(f"Learning Rate: {self.cfg.get('lr', 0.01)}")
        print(f"Hidden Dim:  {self.cfg.get('hidden_dim', 16)}")
        print(f"Dropout:     {self.cfg.get('dropout', 0.5)}")
        print(f"{'='*60}\n")
        
        # Load data
        data = self._load_data()
        
        # Create model and optimizer
        model = self._create_model(data)
        optimizer = self._create_optimizer(model)
        
        # Train
        trainer = Trainer(model, data, optimizer, self.cfg, self.device)
        model, stats = trainer.train()
        
        return model, stats


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train graph neural networks on node classification tasks",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Configuration
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file"
    )
    
    # Training overrides
    parser.add_argument(
        "--model_type",
        type=str,
        default=None,
        choices=["gcn", "graphsage", "mlp"],
        help="Override config model_type"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override learning rate"
    )
    parser.add_argument(
        "--save_model",
        type=str,
        default=None,
        help="Override model save path"
    )
    
    # Utility flags
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Clean outputs directory before running"
    )
    parser.add_argument(
        "--clean_images",
        action="store_true",
        help="Also remove figures when cleaning"
    )
    
    return parser.parse_args()


def main():
    """Main entry point for training script."""
    # Parse arguments
    args = parse_arguments()
    
    # Clean outputs if requested
    if args.clean:
        print("Cleaning outputs directory...")
        clean_outputs(clean_images=args.clean_images)
        print("✓ Outputs cleaned\n")
    
    # Run training pipeline
    pipeline = TrainingPipeline(args.config, args)
    model, stats = pipeline.run()
    
    print("✓ Training pipeline completed successfully!")


if __name__ == "__main__":
    main()