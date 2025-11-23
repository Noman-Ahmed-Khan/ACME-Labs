# train.py
"""
Train script for GCN/GraphSAGE/MLP on Cora.

Usage examples:
python train.py --config configs/config.yaml
python train.py --config configs/config.yaml --model_type graphsage --epochs 300 --lr 0.01
"""

import argparse
import yaml
import torch
import torch.nn.functional as F
from gcn_cora.data import load_cora
from gcn_cora.models import GCN, MLP, GraphSAGE
from gcn_cora.utils import set_seed, accuracy, ensure_dir
from gcn_cora.utils import clean_outputs
import os

def load_config(path):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg

def build_model(cfg, input_dim, num_classes):
    mtype = cfg.get("model_type", "gcn").lower()
    if mtype == "mlp":
        return MLP(input_dim, cfg["hidden_dim"], num_classes, dropout=cfg["dropout"])
    elif mtype == "graphsage":
        aggr = cfg.get("graphsage_aggr", "mean")
        return GraphSAGE(input_dim, cfg["hidden_dim"], num_classes, dropout=cfg["dropout"], aggr=aggr)
    else:
        return GCN(input_dim, cfg["hidden_dim"], num_classes, dropout=cfg["dropout"])

def train_loop(model, data, optimizer, cfg, device):
    best_val = 0.0
    best_epoch = 0
    patience = cfg.get("patience", 20)
    save_path = cfg.get("save_model", "outputs/checkpoints/best_model.pt")
    ensure_dir(os.path.dirname(save_path) or ".")

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        optimizer.zero_grad()
        out = model(data)
        loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            out = model(data)
            val_acc = accuracy(out, data.y, data.val_mask)
            train_acc = accuracy(out, data.y, data.train_mask)

        if val_acc > best_val + 1e-12:
            best_val = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), save_path)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d} | Loss: {loss.item():.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | Best Val: {best_val:.4f} (epoch {best_epoch})")

        # early stopping
        if epoch - best_epoch >= patience:
            print(f"No improvement for {patience} epochs (stopping). Best val: {best_val:.4f} at epoch {best_epoch}")
            break

    # load best model
    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()
    with torch.no_grad():
        out = model(data)
        test_acc = accuracy(out, data.y, data.test_mask)
    print(f"Test Accuracy: {test_acc:.4f} (best val {best_val:.4f} at epoch {best_epoch})")
    return model, {"best_val": best_val, "best_epoch": best_epoch, "test_acc": test_acc}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--model_type", type=str, default=None, help="Override config model_type (gcn, graphsage, mlp)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--save_model", type=str, default=None)

    parser.add_argument("--clean", action="store_true", help="Clean outputs before running.")
    parser.add_argument("--clean_images", action="store_true", help="Also remove figures.")

    args = parser.parse_args()

    if args.clean:
        clean_outputs(clean_images=args.clean_images)

    cfg = load_config(args.config)

    # override via CLI if provided
    if args.model_type is not None:
        cfg["model_type"] = args.model_type
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.lr is not None:
        cfg["lr"] = args.lr
    if args.save_model is not None:
        cfg["save_model"] = args.save_model

    # seeds and device
    set_seed(cfg.get("seed", 42))
    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print("Model type:", cfg.get("model_type", "gcn"))

    data = load_cora(root=cfg.get("root", "data/Cora"), normalize_features=cfg.get("normalize_features", True))
    data = data.to(device)

    input_dim = data.num_node_features
    num_classes = int(data.y.max().item()) + 1

    model = build_model(cfg, input_dim, num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 0.01), weight_decay=cfg.get("weight_decay", 5e-4))

    ensure_dir(os.path.dirname(cfg.get("save_model", "outputs/checkpoints/best_model.pt")))

    model, stats = train_loop(model, data, optimizer, cfg, device)

if __name__ == "__main__":
    main()
