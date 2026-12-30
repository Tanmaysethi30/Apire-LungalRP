import os
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import classification_report, roc_auc_score
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BEST_MODEL_PATH, CHECKPOINTS_DIR, FIGURES_DIR
from src.model import PulmonaryAirwayGNN
from src.dataset import SyntheticPulmonaryCohort, collate_pulmonary_graphs

def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Running on device: {device}")

    # 1. Dataset Preparation
    print("[*] Generating cohort samples (Healthy, COPD-Emphysema, COPD-Bronchitis, Severe Asthma)...")
    dataset = SyntheticPulmonaryCohort(samples_per_class=120)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=16, shuffle=True, collate_fn=collate_pulmonary_graphs)
    val_loader = DataLoader(val_set, batch_size=16, shuffle=False, collate_fn=collate_pulmonary_graphs)

    # 2. Model Initialization
    model = PulmonaryAirwayGNN(node_in_dim=5, edge_in_dim=4, hidden_dim=64, num_classes=4).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # 3. Training Loop
    epochs = 25
    best_val_loss = float('inf')
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("[*] Starting training...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batched_g, labels in train_loader:
            batched_g = batched_g.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(batched_g, batched_g.ndata['feat'], batched_g.edata['feat'])
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)

        epoch_loss = total_loss / len(train_set)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batched_g, labels in val_loader:
                batched_g = batched_g.to(device)
                labels = labels.to(device)
                logits = model(batched_g, batched_g.ndata['feat'], batched_g.edata['feat'])
                val_loss += criterion(logits, labels).item() * labels.size(0)

        val_loss /= len(val_set)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), BEST_MODEL_PATH)

        if epoch % 5 == 0 or epoch == epochs:
            print(f"    Epoch {epoch:02d}/{epochs:02d} | Train Loss: {epoch_loss:.4f} | Val Loss: {val_loss:.4f}")

    # 4. Final Evaluation
    print("\n[*] Loading best checkpoint and evaluating...")
    model.load_state_dict(torch.load(BEST_MODEL_PATH))
    model.eval()

    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for batched_g, labels in val_loader:
            batched_g = batched_g.to(device)
            logits = model(batched_g, batched_g.ndata['feat'], batched_g.edata['feat'])
            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    class_names = ["Healthy", "COPD-Emphysema", "COPD-Bronchitis", "Severe Asthma"]
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

    auc = roc_auc_score(all_labels, np.array(all_probs), multi_class='ovr')
    print(f"One-vs-Rest Macro AUC-ROC: {auc:.4f}")

    # 5. Per-Disease Graph & Biomarker Explainability Suite
    print("\n==================================================================================")
    print("PER-DISEASE GRAPH TOPOLOGY & GNN EXPLAINABILITY ANALYSIS")
    print("==================================================================================")

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    for cls_idx, cls_name in enumerate(class_names):
        # Find first graph of this class in dataset
        sample_g, _ = next((g, l) for g, l in dataset if l == cls_idx)
        sample_g = sample_g.to(device)

        with torch.no_grad():
            logits, node_weights = model(sample_g, sample_g.ndata['feat'], sample_g.edata['feat'], return_attention=True)
            probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()
            attn = F.softmax(node_weights, dim=0).squeeze().cpu().numpy()

        n_nodes = sample_g.num_nodes()
        n_segments = sample_g.num_edges() // 2  # Divided by 2 due to bidirectional edges
        mean_la = sample_g.edata['feat'][:, 0].mean().item()
        mean_wa = sample_g.edata['feat'][:, 1].mean().item()
        mean_pi10 = sample_g.edata['feat'][:, 2].mean().item()

        z_coords = sample_g.ndata['feat'][:, 0].cpu().numpy()
        y_coords = sample_g.ndata['feat'][:, 1].cpu().numpy()
        upper_attn = attn[z_coords > 0.5].sum() * 100.0

        print(f"\n[{cls_name.upper()}] (Model Confidence: {probs[cls_idx]*100:.2f}%)")
        print(f"  ├─ Graph Topology : {n_nodes} Bifurcation Nodes | {n_segments} Airway Segments")
        print(f"  ├─ Edge Biomarkers: Mean Lumen Area = {mean_la:.2f} mm² | Mean WA% = {mean_wa:.2f}% | Mean Pi10 = {mean_pi10:.2f} mm")
        print(f"  └─ GAP Attention  : Upper-Lobe Weight = {upper_attn:.1f}% | Lower-Lobe Weight = {100-upper_attn:.1f}%")

        # Plot 2D Projection of the 3D Airway Graph colored by GNN Attention
        ax = axes[cls_idx]
        src, dst = sample_g.edges()
        src, dst = src.cpu().numpy(), dst.cpu().numpy()
        for u, v in zip(src[:n_segments], dst[:n_segments]):
            ax.plot([y_coords[u], y_coords[v]], [z_coords[u], z_coords[v]], color='gray', alpha=0.5, linewidth=1.2)
        sc = ax.scatter(y_coords, z_coords, c=attn, cmap='coolwarm', s=60, edgecolors='black', zorder=3)
        ax.set_title(f"{cls_name}\nNodes: {n_nodes} | WA%: {mean_wa:.1f}%", fontsize=11, fontweight='bold')
        ax.set_xlabel("Lateral (Y)")
        ax.set_ylabel("Cranial-Caudal (Z)")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="GNN Attention")

    plt.tight_layout()
    out_img = FIGURES_DIR / "disease_analysis_report.png"
    plt.savefig(out_img, dpi=200)
    print(f"\n[*] Saved visual graph topology & attention maps to: {out_img}")

if __name__ == "__main__":
    main()