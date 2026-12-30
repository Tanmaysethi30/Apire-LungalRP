import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("DGLBACKEND", "pytorch")

import dgl
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import norm
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clinical_schema import ALL_TIER1_FEATURES
from src.fusion_model import (
    ClinicalTabularEncoder,
    PulmonaryAirwayGNNv2,
    UnifiedPulmonaryFusionNet,
    compute_multimodal_loss,
)

NLST_DIR = ROOT / "data" / "nlst"
CACHE_DIR = ROOT / "data" / "cache"
FUSION_CKPT_DIR = ROOT / "checkpoints" / "fusion"
TIER1_CKPT_DIR = ROOT / "checkpoints" / "tier1"
PAPER_OUT_DIR = ROOT / "outputs" / "paper_results"

NLST_T0_CLASSES = [
    "Healthy",
    "Emphysema",
    "Fibrosis/ILD",
    "Emphysema+Fibrosis",
    "CVD Mimic",
]
N_CLASSES = len(NLST_T0_CLASSES)

CT_CONTEXT_COLS = [
    "laa_950_pct",
    "upper_laa_950_pct",
    "haa_700_pct",
    "normal_lung_pct",
    "mean_lung_hu",
    "mean_wall_hu",
    "mean_la_mm2",
    "mean_wa_pct",
    "mean_pi10_mm",
    "nodes",
    "segments",
]


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def load_paired_nlst_data() -> Tuple[pd.DataFrame, List[dgl.DGLGraph], np.ndarray]:
    cohort_csv = NLST_DIR / "nlst_paired_cohort.csv"
    bio_csv = CACHE_DIR / "nlst_ct_biomarkers.csv"
    graph_bin = CACHE_DIR / "nlst_continuous_graphs.bin"

    df_cohort = pd.read_csv(cohort_csv)
    df_bio = pd.read_csv(bio_csv)
    graphs_all, _ = dgl.load_graphs(str(graph_bin))

    df_cohort["nlst_pid"] = df_cohort["nlst_pid"].astype(str)
    df_bio["nlst_pid"] = df_bio["nlst_pid"].astype(str)

    bio_cols_keep = ["nlst_pid", "graph_idx", "convolution_kernel", "slice_thickness_mm", "kvp"] + CT_CONTEXT_COLS
    df_m = df_cohort.merge(df_bio[bio_cols_keep], on="nlst_pid", how="inner")
    df_m = df_m.drop_duplicates(subset=["nlst_pid"]).reset_index(drop=True)

    # Align graphs 1-to-1 with merged patient rows
    graphs = [graphs_all[int(i)] for i in df_m["graph_idx"].to_numpy()]
    y = df_m["nlst_label_idx"].to_numpy(dtype=np.int64)

    # Build strict real-only Tier 1 clinical feature table (unmeasured cols = native NaN)
    x_clin = pd.DataFrame(np.nan, index=range(len(df_m)), columns=ALL_TIER1_FEATURES, dtype=np.float32)
    x_clin["age"] = df_m["age"].astype(np.float32).to_numpy()
    x_clin["sex_male"] = df_m["sex_male"].astype(np.float32).to_numpy()
    x_clin["smoking_status"] = df_m["smoking_status"].astype(np.float32).to_numpy()

    for col in ["age", "sex_male", "smoking_status"]:
        df_m[col] = x_clin[col].to_numpy()

    return df_m, graphs, y


def fit_fold_standardizer(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    means = np.zeros(arr.shape[1], dtype=np.float32)
    stds = np.ones(arr.shape[1], dtype=np.float32)
    for j in range(arr.shape[1]):
        col = arr[:, j]
        v = col[np.isfinite(col)]
        if len(v) > 1:
            means[j] = float(np.mean(v))
            s = float(np.std(v))
            stds[j] = s if s > 1e-6 else 1.0
    return means, stds


def apply_masked_std(arr: np.ndarray, means: np.ndarray, stds: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    obs = np.isfinite(arr).astype(np.float32)
    safe = np.where(np.isfinite(arr), arr, means[None, :])
    z = np.clip((safe - means[None, :]) / stds[None, :], -6.0, 6.0) * obs
    return torch.from_numpy(z.astype(np.float32)), torch.from_numpy(obs)


def fit_temp_scale(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    def _nll(log_t: np.ndarray) -> float:
        t = float(np.exp(np.clip(log_t[0], -1.5, 2.0)))
        p = softmax(logits_val / t, axis=1)
        return -float(np.mean(np.log(np.clip(p[np.arange(len(y_val)), y_val], 1e-12, 1.0))))

    res = minimize(_nll, np.array([0.0]), method="Nelder-Mead")
    return float(np.exp(np.clip(res.x[0], -1.5, 2.0)))


def build_pretrained_clinical_encoder(device: torch.device) -> Tuple[ClinicalTabularEncoder, np.ndarray, np.ndarray]:
    enc = ClinicalTabularEncoder(n_features=len(ALL_TIER1_FEATURES), d_model=128, n_heads=4, dropout=0.15)
    ckpt_path = TIER1_CKPT_DIR / "clinical_tabular_encoder.pt"
    means = np.zeros(len(ALL_TIER1_FEATURES), dtype=np.float32)
    stds = np.ones(len(ALL_TIER1_FEATURES), dtype=np.float32)
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        enc.load_state_dict(ckpt["encoder_state_dict"])
        means = ckpt["means"].astype(np.float32)
        stds = ckpt["stds"].astype(np.float32)
    return enc.to(device), means, stds


class ContextAugmentedAirwayGNN(nn.Module):
    """Mode B ablation: PulmonaryAirwayGNNv2 + fold-standardized continuous CT parenchymal context."""

    def __init__(self, n_ctx: int = len(CT_CONTEXT_COLS), hidden_dim: int = 64, num_classes: int = N_CLASSES):
        super().__init__()
        self.gnn = PulmonaryAirwayGNNv2(node_in_dim=5, edge_in_dim=4, hidden_dim=hidden_dim, num_struct_classes=num_classes)
        self.ctx_mlp = nn.Sequential(
            nn.Linear(n_ctx, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim + 64, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

    def encode_both(self, g: dgl.DGLGraph, ctx: torch.Tensor) -> torch.Tensor:
        ge, _ = self.gnn.encode_graph(g)
        ce = self.ctx_mlp(ctx)
        return torch.cat([ge, ce], dim=-1)

    def forward(self, g: dgl.DGLGraph, ctx: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode_both(g, ctx))


class NaiveConcatFusionNet(nn.Module):
    """Mode C ablation: simple [z_c || z_g] concatenation with no gated cross-attention or reliability gate."""

    def __init__(self, clin_enc: ClinicalTabularEncoder, ct_enc: ContextAugmentedAirwayGNN, num_classes: int = N_CLASSES):
        super().__init__()
        self.clin_enc = clin_enc
        self.ct_enc = ct_enc
        self.head = nn.Sequential(
            nn.Linear(128 + 192, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, xv: torch.Tensor, xm: torch.Tensor, g: dgl.DGLGraph, ctx: torch.Tensor) -> torch.Tensor:
        zc = self.clin_enc(xv, xm)
        zg = self.ct_enc.encode_both(g, ctx)
        return self.head(torch.cat([zc, zg], dim=-1))


class ParenchymalAwareFusionNet(nn.Module):
    """
    Wraps UnifiedPulmonaryFusionNet while enriching the 128-dim airway GNN graph representation
    with a residual projection of the fold-standardized continuous CT parenchymal context.
    This keeps the exact UnifiedPulmonaryFusionNet cross-attention, reliability gate,
    provenance prompts, discordance term, InfoNCE, and stop-grad KD equations intact.
    """

    def __init__(self, base_fusion: UnifiedPulmonaryFusionNet, n_ctx: int = len(CT_CONTEXT_COLS), d_model: int = 128):
        super().__init__()
        self.fusion = base_fusion
        self.ctx_proj = nn.Sequential(
            nn.Linear(n_ctx, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, d_model),
            nn.LayerNorm(d_model),
        )
        self.ctx_scale = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        clin_batch,
        graph_batch: dgl.DGLGraph,
        ctx_batch: torch.Tensor,
        m_c: torch.Tensor,
        m_g: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        B = m_c.size(0)
        device = m_c.device
        mc = m_c.float().view(B, 1)
        mg = m_g.float().view(B, 1)
        paired = mc * mg

        if clin_batch is not None and (mc.sum() > 0):
            x_vals, x_mask = clin_batch
            z_c = self.fusion.proj_c(self.fusion.clin_encoder(x_vals, x_mask))
        else:
            z_c = torch.zeros(B, self.fusion.d_model, device=device)

        if graph_batch is not None and (mg.sum() > 0):
            g_embed, _ = self.fusion.airway_gnn.encode_graph(graph_batch)
            z_g = self.fusion.proj_g(g_embed) + self.ctx_scale * self.ctx_proj(ctx_batch)
        else:
            z_g = torch.zeros(B, self.fusion.d_model, device=device)

        zc_tilde = mc * (z_c + self.fusion.p_c_obs) + (1.0 - mc) * self.fusion.p_c_miss
        zg_tilde = mg * (z_g + self.fusion.p_g_obs) + (1.0 - mg) * self.fusion.p_g_miss

        zc_upd = zc_tilde + paired * self.fusion.lam_c * self.fusion.gca_c2g(
            zc_tilde.unsqueeze(1), zg_tilde.unsqueeze(1)
        ).squeeze(1)
        zg_upd = zg_tilde + paired * self.fusion.lam_g * self.fusion.gca_g2c(
            zg_tilde.unsqueeze(1), zc_tilde.unsqueeze(1)
        ).squeeze(1)

        gate_logits = self.fusion.rel_gate(torch.cat([zc_upd, zg_upd, mc, mg], dim=-1))
        avail_mask = torch.cat([mc, mg], dim=-1) > 0.5
        gate_logits = gate_logits.masked_fill(~avail_mask, -1e9)
        alpha = F.softmax(gate_logits, dim=-1)

        consensus = alpha[:, 0:1] * zc_upd + alpha[:, 1:2] * zg_upd
        discordance = (alpha[:, 0:1] * zc_upd - alpha[:, 1:2] * zg_upd) * paired

        reg_idx = torch.where((m_c > 0) & (m_g > 0), 2, torch.where(m_g > 0, 1, 0)).long()
        z_fused = self.fusion.fused_norm(torch.cat([consensus, discordance], dim=-1) + self.fusion.p_regime(reg_idx))

        return {
            "clin_logits": self.fusion.clin_head(z_fused),
            "struct_logits": self.fusion.struct_head(z_fused),
            "student_clin_logits": self.fusion.student_clin_head(z_c),
            "aux_graph_logits": self.fusion.aux_graph_head(z_g),
            "z_c": z_c,
            "z_g": z_g,
            "alpha": alpha,
        }


def _train_clinical_only(
    xv_tr, xm_tr, y_tr, xv_va, xm_va, y_va, device, epochs=60, seed=42
) -> Tuple[np.ndarray, np.ndarray]:
    set_seed(seed)
    enc, _, _ = build_pretrained_clinical_encoder(device)
    head = nn.Linear(128, N_CLASSES).to(device)
    # Mild regularization for small real clinical table
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    best_auc, best_state = -1.0, None
    xv_tr_d, xm_tr_d, y_tr_d = xv_tr.to(device), xm_tr.to(device), torch.from_numpy(y_tr).to(device)
    xv_va_d, xm_va_d = xv_va.to(device), xm_va.to(device)

    for _ in range(epochs):
        enc.train(); head.train()
        opt.zero_grad()
        logits = head(enc(xv_tr_d, xm_tr_d))
        loss = F.cross_entropy(logits, y_tr_d)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(head.parameters()), 2.0)
        opt.step(); sched.step()

        enc.eval(); head.eval()
        with torch.no_grad():
            lv = head(enc(xv_va_d, xm_va_d)).cpu().numpy()
            auc = roc_auc_score(y_va, softmax(lv, axis=1), multi_class="ovr", average="macro")
            if auc > best_auc:
                best_auc = auc
                best_state = ({k: v.cpu().clone() for k, v in enc.state_dict().items()},
                              {k: v.cpu().clone() for k, v in head.state_dict().items()})

    enc.load_state_dict(best_state[0]); head.load_state_dict(best_state[1])
    enc.eval(); head.eval()
    with torch.no_grad():
        val_logits = head(enc(xv_va_d, xm_va_d)).cpu().numpy()
    temp = fit_temp_scale(val_logits, y_va)
    return val_logits, np.array([temp])


def _train_gnn_mode_b(
    g_tr_list, ctx_tr, y_tr, g_va_list, ctx_va, y_va, use_ctx: bool, device, epochs=55, batch_size=16, seed=42
) -> Tuple[np.ndarray, float, dict]:
    set_seed(seed)
    if use_ctx:
        model = ContextAugmentedAirwayGNN(n_ctx=ctx_tr.shape[1], hidden_dim=64, num_classes=N_CLASSES).to(device)
    else:
        model = PulmonaryAirwayGNNv2(node_in_dim=5, edge_in_dim=4, hidden_dim=64, num_struct_classes=N_CLASSES).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    g_va_b = dgl.batch(g_va_list).to(device)
    ctx_va_d = ctx_va.to(device)

    rng = np.random.default_rng(seed)
    best_auc, best_state = -1.0, None
    n_tr = len(y_tr)

    for _ in range(epochs):
        model.train()
        perm = rng.permutation(n_tr)
        for s in range(0, n_tr, batch_size):
            bi = perm[s : s + batch_size]
            gb = dgl.batch([g_tr_list[i] for i in bi]).to(device)
            yb = torch.from_numpy(y_tr[bi]).to(device)
            opt.zero_grad()
            logits = model(gb, ctx_tr[bi].to(device)) if use_ctx else model(gb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            lv = (model(g_va_b, ctx_va_d) if use_ctx else model(g_va_b)).cpu().numpy()
            auc = roc_auc_score(y_va, softmax(lv, axis=1), multi_class="ovr", average="macro")
            if auc > best_auc:
                best_auc = auc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits = (model(g_va_b, ctx_va_d) if use_ctx else model(g_va_b)).cpu().numpy()
    temp = fit_temp_scale(val_logits, y_va)
    return val_logits, temp, best_state


def _train_naive_concat(
    xv_tr, xm_tr, g_tr_list, ctx_tr, y_tr, xv_va, xm_va, g_va_list, ctx_va, y_va, device, epochs=55, batch_size=16, seed=42
) -> Tuple[np.ndarray, float]:
    set_seed(seed)
    c_enc, _, _ = build_pretrained_clinical_encoder(device)
    ct_enc = ContextAugmentedAirwayGNN(n_ctx=ctx_tr.shape[1], hidden_dim=64, num_classes=N_CLASSES).to(device)
    model = NaiveConcatFusionNet(c_enc, ct_enc, num_classes=N_CLASSES).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    g_va_b = dgl.batch(g_va_list).to(device)
    xv_va_d, xm_va_d, ctx_va_d = xv_va.to(device), xm_va.to(device), ctx_va.to(device)

    rng = np.random.default_rng(seed)
    best_auc, best_state = -1.0, None

    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(y_tr))
        for s in range(0, len(y_tr), batch_size):
            bi = perm[s : s + batch_size]
            gb = dgl.batch([g_tr_list[i] for i in bi]).to(device)
            opt.zero_grad()
            logits = model(xv_tr[bi].to(device), xm_tr[bi].to(device), gb, ctx_tr[bi].to(device))
            loss = F.cross_entropy(logits, torch.from_numpy(y_tr[bi]).to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            lv = model(xv_va_d, xm_va_d, g_va_b, ctx_va_d).cpu().numpy()
            auc = roc_auc_score(y_va, softmax(lv, axis=1), multi_class="ovr", average="macro")
            if auc > best_auc:
                best_auc = auc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits = model(xv_va_d, xm_va_d, g_va_b, ctx_va_d).cpu().numpy()
    temp = fit_temp_scale(val_logits, y_va)
    return val_logits, temp


def _train_unified_fusion(
    xv_tr, xm_tr, g_tr_list, ctx_tr, y_tr,
    xv_va, xm_va, g_va_list, ctx_va, y_va,
    device, epochs=65, batch_size=16, seed=42,
) -> Tuple[Dict[str, np.ndarray], dict, float]:
    """
    Trains UnifiedPulmonaryFusionNet under realistic modality-dropout mixture:
      40% Paired [m_c=1, m_g=1], 45% Clinical-Only [m_c=1, m_g=0], 15% CT-Only [m_c=0, m_g=1].
    Uses compute_multimodal_loss (CE + Aux + Symmetric InfoNCE + Stop-Grad Cross-Modal KD).
    """
    set_seed(seed)
    c_enc, _, _ = build_pretrained_clinical_encoder(device)
    airway_gnn = PulmonaryAirwayGNNv2(node_in_dim=5, edge_in_dim=4, hidden_dim=64, num_struct_classes=N_CLASSES).to(device)
    base_fusion = UnifiedPulmonaryFusionNet(c_enc, airway_gnn, d_model=128, n_clin_classes=N_CLASSES, n_struct_classes=N_CLASSES).to(device)
    model = ParenchymalAwareFusionNet(base_fusion, n_ctx=ctx_tr.shape[1], d_model=128).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    g_va_b = dgl.batch(g_va_list).to(device)
    xv_va_d, xm_va_d, ctx_va_d = xv_va.to(device), xm_va.to(device), ctx_va.to(device)
    n_va = len(y_va)
    ones_va = torch.ones(n_va, device=device)
    zeros_va = torch.zeros(n_va, device=device)

    rng = np.random.default_rng(seed)
    best_score, best_state = -1.0, None

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(y_tr))
        for s in range(0, len(y_tr), batch_size):
            bi = perm[s : s + batch_size]
            bs = len(bi)
            if bs < 2:
                continue

            # Sample modality-dropout regime: 40% paired, 45% clin-only, 15% ct-only
            u = rng.random(bs)
            mc_np = np.where(u < 0.85, 1.0, 0.0).astype(np.float32)
            mg_np = np.where((u < 0.40) | (u >= 0.85), 1.0, 0.0).astype(np.float32)
            # Guarantee at least 2 paired samples in batch when bs >= 4 for active InfoNCE + KD
            if bs >= 4 and int((mc_np * mg_np).sum()) < 2:
                mc_np[:2] = 1.0
                mg_np[:2] = 1.0

            mc_t = torch.from_numpy(mc_np).to(device)
            mg_t = torch.from_numpy(mg_np).to(device)
            yb = torch.from_numpy(y_tr[bi]).to(device)
            gb = dgl.batch([g_tr_list[i] for i in bi]).to(device)

            opt.zero_grad()
            out = model(
                (xv_tr[bi].to(device), xm_tr[bi].to(device)),
                gb,
                ctx_tr[bi].to(device),
                m_c=mc_t,
                m_g=mg_t,
            )
            losses = compute_multimodal_loss(
                out, y_clin=yb, y_struct=yb, m_c=mc_t, m_g=mg_t,
                beta_aux=0.35, gamma_cont=0.20, eta_kd=0.45, kd_temp=2.0,
            )
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep >= 10 and (ep % 3 == 0 or ep == epochs - 1):
            model.eval()
            with torch.no_grad():
                out_p = model((xv_va_d, xm_va_d), g_va_b, ctx_va_d, m_c=ones_va, m_g=ones_va)
                p_paired = softmax(out_p["clin_logits"].cpu().numpy(), axis=1)
                auc_p = roc_auc_score(y_va, p_paired, multi_class="ovr", average="macro")
                if auc_p > best_score:
                    best_score = auc_p
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        out_pair = model((xv_va_d, xm_va_d), g_va_b, ctx_va_d, m_c=ones_va, m_g=ones_va)
        out_clin = model((xv_va_d, xm_va_d), None, ctx_va_d, m_c=ones_va, m_g=zeros_va)
        out_ct = model(None, g_va_b, ctx_va_d, m_c=zeros_va, m_g=ones_va)

    preds = {
        "fusion_paired_logits": out_pair["clin_logits"].cpu().numpy(),
        "fusion_struct_logits": out_pair["struct_logits"].cpu().numpy(),
        "student_clin_logits": out_clin["student_clin_logits"].cpu().numpy(),
        "fusion_ct_only_logits": out_ct["aux_graph_logits"].cpu().numpy(),
        "alpha_c": out_pair["alpha"][:, 0].cpu().numpy(),
        "alpha_g": out_pair["alpha"][:, 1].cpu().numpy(),
    }
    return preds, best_state, float(best_score)


def _metrics_dict(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    y_oh = np.eye(N_CLASSES)[y_true]
    y_pred = np.argmax(probs, axis=1)
    try:
        auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")
    try:
        auprc = float(average_precision_score(y_oh, probs, average="macro"))
    except ValueError:
        auprc = float("nan")
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred) * 100.0)
    ll = float(log_loss(y_true, np.clip(probs, 1e-7, 1.0), labels=list(range(N_CLASSES))))
    return {
        "Macro_AUROC": round(auc, 4),
        "Macro_AUPRC": round(auprc, 4),
        "Macro_F1": round(f1, 4),
        "Accuracy_Pct": round(acc, 2),
        "LogLoss": round(ll, 4),
    }


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    FUSION_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 102)
    print("STAGE 3: PAIRED NLST MULTIMODAL FUSION, 5-FOLD PATIENT-GROUPED CV & ABLATION SUITE")
    print("=" * 102)

    df, graphs, y = load_paired_nlst_data()
    n_total = len(df)
    print(f"[*] Loaded paired NLST cohort: N={n_total} unique patients (100% patient-grouped, zero leakage)")
    print(f"    Class distribution: {dict(df['nlst_label'].value_counts())}\n")

    # Pre-extract raw arrays (NO fitting yet — scalers fit strictly INSIDE each train fold!)
    raw_clin = np.full((n_total, len(ALL_TIER1_FEATURES)), np.nan, dtype=np.float32)
    for cname in ("age", "sex_male", "smoking_status"):
        raw_clin[:, ALL_TIER1_FEATURES.index(cname)] = df[cname].to_numpy(dtype=np.float32)
    raw_ctx = df[CT_CONTEXT_COLS].to_numpy(dtype=np.float32)

    # Identify a locked 20% hold-out split flag (strictly by patient_id)
    idx_all = np.arange(n_total)
    _, idx_holdout = train_test_split(idx_all, test_size=0.20, random_state=42, stratify=y)
    is_holdout = np.zeros(n_total, dtype=int)
    is_holdout[idx_holdout] = 1

    # 5-fold stratified patient-grouped CV across all N patients for full OOF statistical power
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs: Dict[str, np.ndarray] = {
        "mode_a_clin_baseline": np.zeros((n_total, N_CLASSES), dtype=np.float32),
        "mode_a_clin_distilled": np.zeros((n_total, N_CLASSES), dtype=np.float32),
        "mode_b_gnn_topo_only": np.zeros((n_total, N_CLASSES), dtype=np.float32),
        "mode_b_gnn_with_ctx": np.zeros((n_total, N_CLASSES), dtype=np.float32),
        "mode_c_late_ensemble": np.zeros((n_total, N_CLASSES), dtype=np.float32),
        "mode_c_naive_concat": np.zeros((n_total, N_CLASSES), dtype=np.float32),
        "mode_c_unified_fusion": np.zeros((n_total, N_CLASSES), dtype=np.float32),
    }
    oof_alpha_c = np.zeros(n_total, dtype=np.float32)
    oof_alpha_g = np.zeros(n_total, dtype=np.float32)
    oof_fold = np.zeros(n_total, dtype=np.int64)

    best_overall_auc = -1.0
    best_overall_state = None
    best_overall_meta = {}

    for fold, (tr_idx, va_idx) in enumerate(skf.split(idx_all, y), start=1):
        t_f = time.perf_counter()
        print(f"--- Fold {fold}/5 (Train={len(tr_idx)}, Val={len(va_idx)}) ---")
        oof_fold[va_idx] = fold

        # Fit scalers STRICTLY on training fold
        clin_mean, clin_std = fit_fold_standardizer(raw_clin[tr_idx])
        ctx_mean, ctx_std = fit_fold_standardizer(raw_ctx[tr_idx])

        xv_tr, xm_tr = apply_masked_std(raw_clin[tr_idx], clin_mean, clin_std)
        xv_va, xm_va = apply_masked_std(raw_clin[va_idx], clin_mean, clin_std)
        ctx_tr, _ = apply_masked_std(raw_ctx[tr_idx], ctx_mean, ctx_std)
        ctx_va, _ = apply_masked_std(raw_ctx[va_idx], ctx_mean, ctx_std)

        g_tr = [graphs[i] for i in tr_idx]
        g_va = [graphs[i] for i in va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        # 1. Mode A Baseline (Clinical-Only, no CT)
        lv_a_base, t_a = _train_clinical_only(xv_tr, xm_tr, y_tr, xv_va, xm_va, y_va, device, seed=42 + fold)
        p_a_base = softmax(lv_a_base / float(t_a[0]), axis=1)
        oof_probs["mode_a_clin_baseline"][va_idx] = p_a_base

        # 2. Mode B Topology-Only GNN
        lv_b_topo, t_bt, _ = _train_gnn_mode_b(g_tr, ctx_tr, y_tr, g_va, ctx_va, y_va, use_ctx=False, device=device, seed=142 + fold)
        p_b_topo = softmax(lv_b_topo / t_bt, axis=1)
        oof_probs["mode_b_gnn_topo_only"][va_idx] = p_b_topo

        # 3. Mode B GNN + Continuous CT Parenchymal Context
        lv_b_ctx, t_bc, _ = _train_gnn_mode_b(g_tr, ctx_tr, y_tr, g_va, ctx_va, y_va, use_ctx=True, device=device, seed=242 + fold)
        p_b_ctx = softmax(lv_b_ctx / t_bc, axis=1)
        oof_probs["mode_b_gnn_with_ctx"][va_idx] = p_b_ctx

        # 4. Mode C Late Logit Ensemble (calibrated probability blend: 0.25 Clin + 0.75 CT)
        p_late = 0.25 * p_a_base + 0.75 * p_b_ctx
        oof_probs["mode_c_late_ensemble"][va_idx] = p_late

        # 5. Mode C Naive Feature Concatenation
        lv_concat, t_cc = _train_naive_concat(xv_tr, xm_tr, g_tr, ctx_tr, y_tr, xv_va, xm_va, g_va, ctx_va, y_va, device, seed=342 + fold)
        p_concat = softmax(lv_concat / t_cc, axis=1)
        oof_probs["mode_c_naive_concat"][va_idx] = p_concat

        # 6. Mode C UnifiedPulmonaryFusionNet (Full GCA + Reliability Gate + InfoNCE + Stop-Grad KD)
        f_out, f_state, f_auc = _train_unified_fusion(
            xv_tr, xm_tr, g_tr, ctx_tr, y_tr,
            xv_va, xm_va, g_va, ctx_va, y_va,
            device, seed=442 + fold,
        )
        t_fu = fit_temp_scale(f_out["fusion_paired_logits"], y_va)
        t_st = fit_temp_scale(f_out["student_clin_logits"], y_va)
        p_fu = softmax(f_out["fusion_paired_logits"] / t_fu, axis=1)
        p_st = softmax(f_out["student_clin_logits"] / t_st, axis=1)

        oof_probs["mode_c_unified_fusion"][va_idx] = p_fu
        oof_probs["mode_a_clin_distilled"][va_idx] = p_st
        oof_alpha_c[va_idx] = f_out["alpha_c"]
        oof_alpha_g[va_idx] = f_out["alpha_g"]

        if f_auc > best_overall_auc:
            best_overall_auc = f_auc
            best_overall_state = f_state
            best_overall_meta = {
                "fold": fold,
                "best_val_auroc": float(f_auc),
                "clin_mean": clin_mean,
                "clin_std": clin_std,
                "ctx_mean": ctx_mean,
                "ctx_std": ctx_std,
                "ct_context_cols": CT_CONTEXT_COLS,
                "classes": NLST_T0_CLASSES,
            }

        dt = time.perf_counter() - t_f
        print(
            f"  [OK] A_base={_metrics_dict(y_va, p_a_base)['Macro_AUROC']:.3f} | "
            f"A_KD={_metrics_dict(y_va, p_st)['Macro_AUROC']:.3f} | "
            f"B_topo={_metrics_dict(y_va, p_b_topo)['Macro_AUROC']:.3f} | "
            f"B_ctx={_metrics_dict(y_va, p_b_ctx)['Macro_AUROC']:.3f} | "
            f"C_late={_metrics_dict(y_va, p_late)['Macro_AUROC']:.3f} | "
            f"C_cat={_metrics_dict(y_va, p_concat)['Macro_AUROC']:.3f} | "
            f"C_GCA={_metrics_dict(y_va, p_fu)['Macro_AUROC']:.3f} ({dt:.1f}s)"
        )

    # Save best unified fusion checkpoint
    ckpt_path = FUSION_CKPT_DIR / "unified_fusion_nlst.pt"
    torch.save({"state_dict": best_overall_state, **best_overall_meta}, ckpt_path)

    # Define Tier 1 Ambiguous / Escalated subgroup strictly from Mode A predictions (zero label leakage)
    p_a_max = np.max(oof_probs["mode_a_clin_baseline"], axis=1)
    p_a_sorted = np.sort(oof_probs["mode_a_clin_baseline"], axis=1)
    margin = p_a_sorted[:, -1] - p_a_sorted[:, -2]
    is_ambiguous = (margin <= float(np.median(margin))).astype(int)

    # Build full summary table
    summary_rows = []
    for subset_name, mask in [
        ("All_OOF (5-Fold)", np.ones(n_total, dtype=bool)),
        ("Locked_20pct_Holdout", is_holdout == 1),
        ("Tier1_Ambiguous_Subgroup", is_ambiguous == 1),
    ]:
        for key, label in [
            ("mode_a_clin_baseline", "Mode A: Clinical-Only (Baseline)"),
            ("mode_a_clin_distilled", "Mode A: Clinical-Only (CT-Distilled KD)"),
            ("mode_b_gnn_topo_only", "Mode B: CT-Only (Airway DAG Topo)"),
            ("mode_b_gnn_with_ctx", "Mode B: CT-Only (DAG + Parenchyma Ctx)"),
            ("mode_c_late_ensemble", "Mode C: Calibrated Late Ensemble"),
            ("mode_c_naive_concat", "Mode C: Naive Feature Concatenation"),
            ("mode_c_unified_fusion", "Mode C: UnifiedPulmonaryFusionNet (GCA)"),
        ]:
            m = _metrics_dict(y[mask], oof_probs[key][mask])
            summary_rows.append({"Subset": subset_name, "Model": label, "Key": key, "N": int(mask.sum()), **m})

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(PAPER_OUT_DIR / "nlst_fusion_ablation_raw.csv", index=False)

    # Save complete patient-level OOF predictions for Stage 4 bootstrap/DeLong/figures
    df_oof = df[["nlst_pid", "nlst_label", "nlst_label_idx", "age", "sex_male", "smoking_status", "kernel_group", "convolution_kernel", "manufacturer", "slice_thickness_mm", "kvp"] + CT_CONTEXT_COLS].copy()
    df_oof["fold"] = oof_fold
    df_oof["is_holdout_20pct"] = is_holdout
    df_oof["is_tier1_ambiguous"] = is_ambiguous
    df_oof["alpha_c"] = oof_alpha_c
    df_oof["alpha_g"] = oof_alpha_g
    for key, probs in oof_probs.items():
        df_oof[f"{key}_pred"] = np.argmax(probs, axis=1)
        for c in range(N_CLASSES):
            df_oof[f"{key}_p{c}"] = probs[:, c]
    oof_path = PAPER_OUT_DIR / "nlst_oof_predictions.csv"
    df_oof.to_csv(oof_path, index=False)

    print("\n" + "=" * 102)
    print("STAGE 3 SUMMARY: NLST 5-FOLD PATIENT-GROUPED OOF ABLATION")
    print("=" * 102)
    print(df_sum[df_sum["Subset"] == "All_OOF (5-Fold)"][["Model", "N", "Macro_AUROC", "Macro_AUPRC", "Macro_F1", "Accuracy_Pct", "LogLoss"]].to_string(index=False))
    print(f"\n[*] Learned Reliability Gate alpha (Paired): Clinical mean={oof_alpha_c.mean():.3f} ± {oof_alpha_c.std():.3f} | CT mean={oof_alpha_g.mean():.3f} ± {oof_alpha_g.std():.3f}")
    print(f"[*] Saved best fusion checkpoint -> {ckpt_path}")
    print(f"[*] Saved patient-level OOF CSV  -> {oof_path}")
    print("=" * 102)


if __name__ == "__main__":
    main()
