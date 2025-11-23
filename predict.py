# predict.py
"""
Load a saved model and produce predictions.

Examples:
python predict.py --model_path outputs/checkpoints/best_model.pt
python predict.py --model_path outputs/checkpoints/best_model.pt --model_type graphsage
"""

import argparse
import torch
from gcn_cora.data import load_cora
from gcn_cora.models import GCN, MLP, GraphSAGE
import yaml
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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--model_type", type=str, default=None, help="Override config model_type (gcn, graphsage, mlp)")
    parser.add_argument("--nodes", nargs="*", type=int, default=None, help="List of node indices to predict. If empty, outputs all test nodes.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.model_type is not None:
        cfg["model_type"] = args.model_type

    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print("Model type:", cfg.get("model_type", "gcn"))

    data = load_cora(root=cfg.get("root", "data/Cora"), normalize_features=cfg.get("normalize_features", True))
    data = data.to(device)

    input_dim = data.num_node_features
    num_classes = int(data.y.max().item()) + 1

    model = build_model(cfg, input_dim, num_classes).to(device)
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    with torch.no_grad():
        out = model(data)
        preds = out.argmax(dim=1).cpu().numpy()

    if args.nodes:
        for n in args.nodes:
            print(f"Node {n}: predicted class {int(preds[n])} | true class {int(data.y[n].item())}")
    else:
        # default: print predictions for all test nodes
        test_mask = data.test_mask.cpu().numpy()
        test_indices = [i for i, m in enumerate(test_mask) if m]
        print(f"Number of test nodes: {len(test_indices)}")
        for idx in test_indices:
            print(f"{idx}\tpred:{int(preds[idx])}\ttrue:{int(data.y[idx].item())}")

if __name__ == "__main__":
    main()
