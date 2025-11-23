# visualize.py
"""
Visualization utilities:
- t-SNE (or PCA) embedding plot of node embeddings (first model hidden layer)
- Confusion matrix on test set
- NetworkX graph colored by correctness

Supports GCN, GraphSAGE, MLP (embeddings extracted appropriately).
CLI flag --model_type will override config setting if provided.
"""

import argparse
import os
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import networkx as nx

from gcn_cora.data import load_cora
from gcn_cora.models import GCN, MLP, GraphSAGE
from gcn_cora.utils import ensure_dir
from gcn_cora.utils import clean_outputs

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

def get_hidden_embeddings(model, data, device):
    """
    Extract embeddings after first layer for models.
    For GCN/GraphSAGE: use conv1 outputs.
    For MLP: use fc1 outputs.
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

def plot_embeddings(embeds, labels, method="tsne", outpath="outputs/figures/embeddings.png"):
    ensure_dir(os.path.dirname(outpath))
    if method == "pca":
        red = PCA(n_components=2).fit_transform(embeds)
    else:
        red = TSNE(n_components=2, random_state=42).fit_transform(embeds)

    plt.figure(figsize=(8,6))
    num_classes = int(labels.max()) + 1
    for c in range(num_classes):
        idx = labels == c
        plt.scatter(red[idx,0], red[idx,1], label=str(c), s=6)
    plt.legend(title="class", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.title(f"2D embedding ({method})")
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()
    print("Saved embedding plot to", outpath)

def plot_confusion(true, pred, outpath="outputs/figures/confusion_matrix.png"):
    ensure_dir(os.path.dirname(outpath))
    cm = confusion_matrix(true, pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    plt.figure(figsize=(8,6))
    disp.plot(cmap="viridis", colorbar=True)
    plt.title("Confusion matrix")
    plt.savefig(outpath, dpi=150)
    plt.close()
    print("Saved confusion matrix to", outpath)

def plot_graph_accuracy(data, preds, outpath="outputs/figures/graph_accuracy.png"):
    ensure_dir(os.path.dirname(outpath))
    # Build undirected NetworkX graph
    edge_index = data.edge_index.cpu().numpy()
    G = nx.Graph()
    nodes = list(range(data.num_nodes))
    G.add_nodes_from(nodes)
    # edges: edge_index shape [2, num_edges]
    edges = list(zip(edge_index[0].tolist(), edge_index[1].tolist()))
    G.add_edges_from(edges)
    # color by correct/incorrect
    true = data.y.cpu().numpy()
    correct = (preds == true)
    colors = ["green" if c else "red" for c in correct]
    plt.figure(figsize=(8,8))
    pos = nx.spring_layout(G, seed=42, k=0.15)
    nx.draw_networkx_nodes(G, pos, node_size=30, node_color=colors)
    nx.draw_networkx_edges(G, pos, alpha=0.2)
    plt.axis("off")
    plt.title("Graph (green=correct, red=incorrect)")
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()
    print("Saved graph accuracy plot to", outpath)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model_type", default=None, help="Override config model_type (gcn, graphsage, mlp)")
    parser.add_argument("--embed_method", default="tsne", choices=["tsne", "pca"])

    parser.add_argument("--clean", action="store_true", help="Clean outputs before running.")
    parser.add_argument("--clean_images", action="store_true", help="Also remove figures.")

    args = parser.parse_args()

    if args.clean:
        clean_outputs(clean_images=args.clean_images)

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
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    # embeddings
    embeds = get_hidden_embeddings(model, data, device)
    labels = data.y.cpu().numpy()
    model_name = cfg.get("model_type", "gcn").lower()
    embeddings_out = f"outputs/figures/embeddings_{model_name}_{args.embed_method}.png"
    plot_embeddings(embeds, labels, method=args.embed_method, outpath=embeddings_out)

    # predictions & confusion matrix
    with torch.no_grad():
        out = model(data)
        preds = out.argmax(dim=1).cpu().numpy()
    test_idx = data.test_mask.cpu().numpy().astype(bool)
    plot_confusion(labels[test_idx], preds[test_idx], outpath=f"outputs/figures/confusion_matrix_{model_name}.png")

    # graph accuracy plot (full graph)
    plot_graph_accuracy(data, preds, outpath=f"outputs/figures/graph_accuracy_{model_name}.png")

if __name__ == "__main__":
    main()
