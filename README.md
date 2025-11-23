# 📘 GCN & GraphSAGE Node Classification on Cora

**(PyTorch Geometric • Modular • Extensible • Visualization Included)**

This repository provides a clean, modular implementation of **semi-supervised node classification** on the **Cora citation network**, using state-of-the-art Graph Neural Network (GNN) architectures built with **PyTorch Geometric (PyG)**.

It is designed as a **learning-friendly**, **research-ready**, and **extendable** project that includes:

✔ GCN, GraphSAGE, and MLP models
✔ Training, prediction, and visualization scripts
✔ GraphSAGE aggregator sweep & comparison
✔ Config-driven workflow with CLI overrides
✔ Reproducible training
✔ Automated folder cleanup tools

---

# 🔥 Supported Models

| Model           | Description                                                        |
| --------------- | ------------------------------------------------------------------ |
| **`gcn`**       | Classic 2-layer Graph Convolutional Network (Kipf & Welling, 2017) |
| **`graphsage`** | 2-layer GraphSAGE with configurable aggregator (`mean` by default) |
| **`mlp`**       | Simple 2-layer MLP baseline (ignores graph structure)              |

Choose the model in `configs/config.yaml`:

```yaml
model_type: "graphsage"
graphsage_aggr: "mean"
```

Or override it via CLI:

```bash
python train.py --model_type graphsage
```

---

# 📁 Repository Structure

```
gcn_cora_project/
│
├── gcn_cora/                # Core package
│   ├── data.py              # Dataset loader (Cora / Planetoid)
│   ├── models.py            # GCN, GraphSAGE, MLP implementations
│   ├── utils.py             # Accuracy, seed, cleaning tools
│   └── __init__.py
│
├── configs/
│   └── config.yaml          # Global hyperparameters
│
├── outputs/                 # Generated files
│   ├── checkpoints/         # Saved model weights
│   └── figures/             # Embedding plots, confusion matrix, graph viz
│
├── train.py                 # Train any model
├── predict.py               # Load checkpoint & print predictions
├── visualize.py             # Visualize embeddings + confusion matrix
├── sweep_graphsage.py       # GraphSAGE aggregator sweep & comparison
├── clean.py                 # Clean outputs
│
├── requirements.txt
└── README.md
```

---

# 🛠️ Installation

### 1. Create a virtual environment (recommended)

```bash
python3 -m venv venv
source venv/bin/activate   # Linux / macOS
venv\Scripts\activate      # Windows
```

### 2. Install **PyTorch**

👉 Use [https://pytorch.org](https://pytorch.org) to get the correct CUDA/CPU command.

Example CPU:

```bash
pip install torch torchvision torchaudio
```

### 3. Install **PyTorch Geometric**

👉 MUST follow official instructions:
[https://pytorch-geometric.readthedocs.io/](https://pytorch-geometric.readthedocs.io/)

Example (CPU only):

```bash
pip install torch-geometric
```

### 4. Install the remaining packages:

```bash
pip install -r requirements.txt
```

---

# 🚀 How to Use This Project

## ✅ 1. Train a Model

### Default (GCN):

```bash
python train.py --config configs/config.yaml
```

### Train GraphSAGE (CLI override):

```bash
python train.py --config configs/config.yaml --model_type graphsage
```

### Train MLP:

```bash
python train.py --model_type mlp
```

Your best checkpoint will be saved to:

```
outputs/checkpoints/best_model.pt
```

---

## ✅ 2. Make Predictions

Use a saved model:

```bash
python predict.py --model_path outputs/checkpoints/best_model.pt
```

Predict specific nodes:

```bash
python predict.py --model_path outputs/checkpoints/best_model.pt --nodes 0 10 25
```

Override model type if needed:

```bash
python predict.py --model_path outputs/checkpoints/best_model.pt --model_type graphsage
```

---

## ✅ 3. Visualize Results

Generate:

✔ t-SNE / PCA embeddings
✔ Confusion matrix
✔ Graph of correct/incorrect predictions

Run:

```bash
python visualize.py --model_path outputs/checkpoints/best_model.pt
```

PCA instead of t-SNE:

```bash
python visualize.py --model_path outputs/checkpoints/best_model.pt --embed_method pca
```

---

## ✅ 4. GraphSAGE Aggregator Sweep (Comparison)

Compare multiple GraphSAGE aggregators (`mean`, `max`, `sum`, …):

```bash
python sweep_graphsage.py --aggrs mean max sum
```

Outputs include:

* Individual embedding plots
* Saved checkpoints
* **Side-by-side comparison plot**

Stored in:

```
outputs/figures/graphsage_aggregator_comparison_tsne.png
```

---

## ✅ 5. Clean Outputs

### Remove checkpoints only:

```bash
python clean.py
```

### Remove checkpoints AND images:

```bash
python clean.py --clean_images
```

### Clean before training:

```bash
python train.py --clean --clean_images
```

---

# ⚙️ Configuration — `configs/config.yaml`

Key fields:

```yaml
model_type: "gcn"
graphsage_aggr: "mean"
device: "cuda"

epochs: 200
lr: 0.01
hidden_dim: 16
dropout: 0.5
patience: 20

save_model: "outputs/checkpoints/best_model.pt"
normalize_features: true
```

You can change ANY hyperparameter here.

---

# 🔎 Important Files (What They Do)

### **`gcn_cora/data.py`**

Loads the Cora dataset using `Planetoid`, normalizes features, returns a PyG `Data` object.
OR
Use toy data set by specifying dataset name in config

```yaml
dataset: "cora" # "toy"
```

### **`gcn_cora/models.py`**

Contains 3 models:

* `GCN`
* `GraphSAGE`
* `MLP`

Each outputs **log-softmax** predictions for NLL loss.

### **`gcn_cora/utils.py`**

Helper functions:

* `set_seed()` — reproducibility
* `accuracy()` — mask-based accuracy
* `ensure_dir()` — safe directory creation
* `clean_outputs()` — cleaning utility

### **`train.py`**

Training loop with:

* early stopping
* best-model checkpointing
* CLI model override

### **`predict.py`**

Loads a model & prints predicted vs true classes.

### **`visualize.py`**

Creates:

* 2D embedding plots
* Confusion matrix
* Graph correctness visualization

### **`sweep_graphsage.py`**

Trains GraphSAGE across aggregators and generates comparison figure.

---

# 🔄 Reproducibility

The project sets:

```yaml
seed: 42
```

Which controls:

* NumPy
* Python RNG
* PyTorch RNG

⚠️ Note: *Perfect* reproducibility is not guaranteed across GPUs due to CUDA nondeterminism.

---

# 🩻 Troubleshooting

### ❗ `torch_geometric` import error

➡️ Reinstall using official instructions:
[https://pytorch-geometric.readthedocs.io/](https://pytorch-geometric.readthedocs.io/)

### ❗ GPU not being used

Check:

* `configs/config.yaml → device: "cuda"`
* Run:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### ❗ Slow training

Use:

```yaml
device: "cuda"
```

Or reduce:

* epochs
* hidden_dim
* t-SNE (switch to PCA)

---

# 📝 License & Attribution

This project is intended for academic and educational purposes.
Inspired by the official PyTorch Geometric tutorials and the original GCN paper:

> Kipf & Welling, 2017 — “Semi-Supervised Classification with Graph Convolutional Networks”

---
