# sweep_graphsage.py
"""
GraphSAGE aggregator sweep + side-by-side comparison.

This script will:
- For each aggregator in `aggr_list`:
  * set cfg model_type=graphsage and cfg.graphsage_aggr=<aggr>
  * set cfg.save_model to outputs/checkpoints/graphsage_<aggr>.pt
  * train a GraphSAGE model (using the same train loop logic as train.py)
  * save the model and per-model visualizations (embeddings, confusion, graph accuracy)
- After all runs, create a single side-by-side figure comparing the 2D embeddings (t-SNE)
  for each aggregator so you can visually compare how aggregator choice affects embeddings.

Usage example:
python sweep_graphsage.py --config configs/config.yaml --aggrs mean max sum --epochs 200
"""

import argparse
import copy
import os
import yaml
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from gcn_cora.data import load_dataset
from gcn_cora.models import GraphSAGE
from gcn_cora.utils import set_seed, accuracy, ensure_dir
from gcn_cora.utils import clean_outputs
from gcn_cora.utils import clean_outputs

def load_config(path):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg

def train_graphsage(cfg, aggr, device):
    cfg_local = copy.deepcopy(cfg)
    cfg_local["model_type"] = "graphsage"
    cfg_local["graphsage_aggr"] = aggr
    # configure save path for this aggr
    save_dir = os.path.join("outputs", "checkpoints")
    ensure_dir(save_dir)
    cfg_local["save_model"] = f"{save_dir}/graphsage_{aggr}.pt"

    data = load_dataset(
        dataset=cfg.get("dataset", "cora"),
        root=cfg.get("root", "data/Cora"),
        normalize_features=cfg.get("normalize_features", True)
    )
    data = data.to(device)

    input_dim = data.num_node_features
    num_classes = int(data.y.max().item()) + 1

    model = GraphSAGE(input_dim, cfg_local["hidden_dim"], num_classes, dropout=cfg_local["dropout"], aggr=aggr).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg_local.get("lr", 0.01), weight_decay=cfg_local.get("weight_decay", 5e-4))

    best_val = 0.0
    best_epoch = 0
    patience = cfg_local.get("patience", 20)
    save_path = cfg_local["save_model"]
    ensure_dir(os.path.dirname(save_path) or ".")

    for epoch in range(1, cfg_local["epochs"] + 1):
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

        if epoch % 20 == 0 or epoch == 1:
            print(f"[{aggr}] Epoch {epoch:03d} | Loss: {loss.item():.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | Best Val: {best_val:.4f} (epoch {best_epoch})")

        if epoch - best_epoch >= patience:
            print(f"[{aggr}] Early stopping at epoch {epoch}. Best val: {best_val:.4f} at epoch {best_epoch}")
            break

    # load best model and compute final test acc
    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()
    with torch.no_grad():
        out = model(data)
        test_acc = accuracy(out, data.y, data.test_mask)
    print(f"[{aggr}] Finished. Test acc: {test_acc:.4f}, best val: {best_val:.4f} at epoch {best_epoch}")

    # get embeddings and preds
    with torch.no_grad():
        # conv1 embeddings
        embeds = model.conv1(data.x, data.edge_index)
        embeds = torch.relu(embeds).cpu().numpy()
        preds = out.argmax(dim=1).cpu().numpy()
    return {
        "aggr": aggr,
        "model": model,
        "save_path": save_path,
        "embeds": embeds,
        "preds": preds,
        "test_acc": test_acc,
        "best_val": best_val
    }

def plot_side_by_side(embeds_list, labels, aggrs, method="tsne", outpath="outputs/figures/graphsage_comparison_embeddings.png"):
    ensure_dir(os.path.dirname(outpath))
    n = len(embeds_list)
    if method == "pca":
        # quick PCA reduction using sklearn PCA
        from sklearn.decomposition import PCA
        reds = [PCA(n_components=2).fit_transform(e) for e in embeds_list]
    else:
        # to make t-SNE comparable we concatenate then split (t-SNE on combined often gives better alignment)
        combined = np.vstack(embeds_list)
        red_combined = TSNE(n_components=2, random_state=42).fit_transform(combined)
        reds = []
        start = 0
        for e in embeds_list:
            L = e.shape[0]
            reds.append(red_combined[start:start+L])
            start += L

    num_classes = int(labels.max()) + 1
    fig, axes = plt.subplots(1, n, figsize=(5*n, 4))
    if n == 1:
        axes = [axes]
    for i, ax in enumerate(axes):
        red = reds[i]
        for c in range(num_classes):
            idx = labels == c
            ax.scatter(red[idx,0], red[idx,1], s=6, label=str(c))
        ax.set_title(f"GraphSAGE (aggr={aggrs[i]})")
        ax.axis("off")
    # legend on the right-most subplot
    axes[-1].legend(title="class", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()
    print("Saved side-by-side embeddings comparison to", outpath)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--aggrs", nargs="+", default=["mean", "max"], help="List of GraphSAGE aggregators to try")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs in config")
    parser.add_argument("--embed_method", default="tsne", choices=["tsne", "pca"])

    # new cleaning flags
    parser.add_argument("--clean", action="store_true", help="Clean outputs before running training.")
    parser.add_argument("--clean_images", action="store_true", help="Also remove figures.")

    args = parser.parse_args()

    # perform cleaning BEFORE doing anything else
    if args.clean:
        clean_outputs(clean_images=args.clean_images)

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs

    set_seed(cfg.get("seed", 42))
    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    aggrs = args.aggrs

    results = []
    labels = None
    for aggr in aggrs:
        print(f"--- Sweep: GraphSAGE aggr = {aggr} ---")
        res = train_graphsage(cfg, aggr, device)
        results.append(res)
        if labels is None:
            # get labels from data (reload dataset to CPU for labels)
            data = load_dataset(
                dataset=cfg.get("dataset", "cora"),
                root=cfg.get("root", "data/Cora"),
                normalize_features=cfg.get("normalize_features", True)
            )
            labels = data.y.cpu().numpy()

        # also call visualize per model to save confusion/graph images (optional)
        # produce per-aggr embeddings and confusion matrix files
        # embeddings t-SNE per-aggr
        from sklearn.manifold import TSNE
        from sklearn.decomposition import PCA
        emb_out_dir = "outputs/figures"
        ensure_dir(emb_out_dir)
        # per-aggr embedding plot
        per_path = f"{emb_out_dir}/embeddings_graphsage_{aggr}_{args.embed_method}.png"
        if args.embed_method == "pca":
            red = PCA(n_components=2).fit_transform(res["embeds"])
        else:
            red = TSNE(n_components=2, random_state=42).fit_transform(res["embeds"])
        plt.figure(figsize=(6,5))
        num_classes = int(labels.max()) + 1
        for c in range(num_classes):
            idx = labels == c
            plt.scatter(red[idx,0], red[idx,1], label=str(c), s=6)
        plt.legend(title="class", bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.title(f"GraphSAGE aggr={aggr}")
        plt.tight_layout()
        plt.savefig(per_path, dpi=150)
        plt.close()
        print("Saved per-aggr embedding to", per_path)

    # build side-by-side comparison plot
    embeds_list = [r["embeds"] for r in results]
    comparison_out = f"outputs/figures/graphsage_aggregator_comparison_{args.embed_method}.png"
    plot_side_by_side(embeds_list, labels, aggrs, method=args.embed_method, outpath=comparison_out)

    # print summary table
    print("\nSweep summary:")
    for r in results:
        print(f"aggr={r['aggr']}\ttest_acc={r['test_acc']:.4f}\tbest_val={r['best_val']:.4f}\tsaved_model={r['save_path']}")

if __name__ == "__main__":
    main()
