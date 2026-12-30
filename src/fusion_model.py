from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import dgl.function as fn
import dgl.nn as dglnn
from dgl.nn.functional import edge_softmax

STRUCTURAL_CLASSES = [
    "Healthy",
    "COPD-Emphysema",
    "COPD-Bronchitis",
    "Severe Asthma",
    "Structural Mimic (ILD/Bronchiectasis/PTLD)",
]


class EdgeConditionedGATLayer(nn.Module):
    """Edge-conditioned Graph Attention layer operating on bidirectional airway DAGs."""

    def __init__(self, node_in_dim: int, edge_in_dim: int, out_dim: int):
        super().__init__()
        self.fc_node = nn.Linear(node_in_dim, out_dim, bias=False)
        self.fc_edge = nn.Linear(edge_in_dim, out_dim, bias=False)
        self.attn_fc = nn.Linear(3 * out_dim, 1, bias=False)

    def forward(self, g: dgl.DGLGraph, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        with g.local_scope():
            z = self.fc_node(h)
            e_proj = self.fc_edge(e)
            g.ndata["z"] = z
            g.edata["e"] = e_proj

            def _edge_attn(edges):
                cat = torch.cat([edges.src["z"], edges.dst["z"], edges.data["e"]], dim=-1)
                return {"score": F.leaky_relu(self.attn_fc(cat), negative_slope=0.2)}

            g.apply_edges(_edge_attn)
            g.edata["a"] = edge_softmax(g, g.edata["score"])
            g.update_all(fn.u_mul_e("z", "a", "m"), fn.sum("m", "h_out"))
            return g.ndata["h_out"]


class PulmonaryAirwayGNNv2(nn.Module):
    """
    Phase 3 Tier 2 Backbone:
      - Replaces BatchNorm1d with LayerNorm for batch_size=1 clinical serving safety.
      - Exposes encode_graph(g) -> 128-dim [attn_embed || topo_embed].
      - Supports 5-class structural phenotyping (adds Structural Mimic).
    """

    def __init__(
        self,
        node_in_dim: int = 5,
        edge_in_dim: int = 4,
        hidden_dim: int = 64,
        num_struct_classes: int = 5,
        topo_norm_const: float = 60.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.topo_norm_const = topo_norm_const

        self.node_norm = nn.LayerNorm(node_in_dim)
        self.edge_norm = nn.LayerNorm(edge_in_dim)

        self.gat1 = EdgeConditionedGATLayer(node_in_dim, edge_in_dim, hidden_dim)
        self.sage1 = dglnn.SAGEConv(hidden_dim, hidden_dim, aggregator_type="mean")
        self.norm1 = nn.LayerNorm(hidden_dim)

        self.gat2 = EdgeConditionedGATLayer(hidden_dim, edge_in_dim, hidden_dim)
        self.sage2 = dglnn.SAGEConv(hidden_dim, hidden_dim, aggregator_type="mean")
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.gap_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.attn_pooling = dglnn.GlobalAttentionPooling(self.gap_gate)
        self.sum_pooling = dglnn.SumPooling()

        self.struct_classifier = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_struct_classes),
        )

    def encode_graph(self, g: dgl.DGLGraph) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (128-dim graph_embed, per-node attention weights)."""
        h = self.node_norm(g.ndata["feat"])
        e = self.edge_norm(g.edata["feat"])

        h1 = F.elu(self.gat1(g, h, e))
        h1 = self.norm1(F.elu(self.sage1(g, h1)) + h1)

        h2 = F.elu(self.gat2(g, h1, e))
        h2 = self.norm2(F.elu(self.sage2(g, h2)) + h2)

        node_scores = self.gap_gate(h2).squeeze(-1)
        attn_embed = self.attn_pooling(g, h2)
        topo_embed = self.sum_pooling(g, h2) / self.topo_norm_const
        graph_embed = torch.cat([attn_embed, topo_embed], dim=-1)  # [B, 128]
        return graph_embed, node_scores

    def forward(self, g: dgl.DGLGraph) -> torch.Tensor:
        graph_embed, _ = self.encode_graph(g)
        return self.struct_classifier(graph_embed)


class ClinicalTabularEncoder(nn.Module):
    """
    Differentiable Tier 1 Clinical Encoder using parametric affine feature tokenizers
    and learned feature-specific [MASK] tokens (never raw zero-filling for missing labs).
    """

    def __init__(self, n_features: int, d_model: int = 128, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model

        self.feat_weight = nn.Parameter(torch.randn(1, n_features, d_model) * 0.05)
        self.feat_bias = nn.Parameter(torch.zeros(1, n_features, d_model))
        self.mask_tokens = nn.Parameter(torch.randn(1, n_features, d_model) * 0.02)

        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.pool_attn = nn.Linear(d_model, 1)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x_vals: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        """
        x_vals: [B, F] standardized continuous/binary values (0 where missing)
        x_mask: [B, F] binary observation mask (1=observed, 0=missing)
        """
        m = x_mask.float().unsqueeze(-1)
        obs_tokens = x_vals.float().unsqueeze(-1) * self.feat_weight + self.feat_bias
        tokens = m * obs_tokens + (1.0 - m) * self.mask_tokens

        h = self.encoder_layer(tokens)
        attn_w = F.softmax(self.pool_attn(h), dim=1)
        pooled = torch.sum(h * attn_w, dim=1)
        return self.out_norm(pooled)


class GatedCrossAttentionBlock(nn.Module):
    """Sigmoid-Gated Cross-Attention block (COPD-MMDDxNet paradigm)."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.gate = nn.Linear(2 * d_model, d_model)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        qn, kvn = self.norm_q(q), self.norm_kv(kv)
        attn_out, _ = self.attn(qn, kvn, kvn, need_weights=False)
        g = torch.sigmoid(self.gate(torch.cat([qn, kvn], dim=-1)))
        return attn_out * g


class UnifiedPulmonaryFusionNet(nn.Module):
    """
    Asymmetric Missing-Modality Fusion Network connecting ClinicalTabularEncoder
    with PulmonaryAirwayGNNv2 across all three deployment modes:
      - Mode A: Clinical-Only (m_c=1, m_g=0) -> zero 3D CT compute
      - Mode B: Opportunistic CT-Only (m_c=0, m_g=1) -> background hospital scan
      - Mode C: Paired Clinical + CT (m_c=1, m_g=1) -> bidirectional GCA + discordance
    """

    def __init__(
        self,
        clin_encoder: ClinicalTabularEncoder,
        airway_gnn: PulmonaryAirwayGNNv2,
        d_model: int = 128,
        n_clin_classes: int = 5,
        n_struct_classes: int = 5,
    ):
        super().__init__()
        self.d_model = d_model
        self.clin_encoder = clin_encoder
        self.airway_gnn = airway_gnn

        self.proj_c = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model))
        self.proj_g = nn.Sequential(nn.Linear(2 * airway_gnn.hidden_dim, d_model), nn.LayerNorm(d_model))

        # Modality provenance prompts (observed vs. missing)
        self.p_c_obs = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.p_c_miss = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.p_g_obs = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.p_g_miss = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.p_regime = nn.Embedding(3, 2 * d_model)

        # Bidirectional Gated Cross-Attention
        self.gca_c2g = GatedCrossAttentionBlock(d_model)
        self.gca_g2c = GatedCrossAttentionBlock(d_model)
        self.lam_c = nn.Parameter(torch.tensor(0.5))
        self.lam_g = nn.Parameter(torch.tensor(0.5))

        # Availability-masked reliability gate
        self.rel_gate = nn.Sequential(
            nn.Linear(2 * d_model + 2, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )
        self.fused_norm = nn.LayerNorm(2 * d_model)

        # Dual hierarchical heads + clinical-only distillation student head
        self.clin_head = nn.Sequential(
            nn.Linear(2 * d_model, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, n_clin_classes),
        )
        self.struct_head = nn.Sequential(
            nn.Linear(2 * d_model, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, n_struct_classes),
        )
        self.student_clin_head = nn.Linear(d_model, n_clin_classes)
        self.aux_graph_head = nn.Linear(d_model, n_struct_classes)

    def forward(
        self,
        clin_batch: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        graph_batch: Optional[dgl.DGLGraph] = None,
        m_c: Optional[torch.Tensor] = None,
        m_g: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if m_c is None or m_g is None:
            raise ValueError("m_c and m_g modality availability masks must be provided.")

        B = m_c.size(0)
        device = m_c.device
        mc = m_c.float().view(B, 1)
        mg = m_g.float().view(B, 1)
        paired = mc * mg

        if clin_batch is not None and (mc.sum() > 0):
            x_vals, x_mask = clin_batch
            z_c = self.proj_c(self.clin_encoder(x_vals, x_mask))
        else:
            z_c = torch.zeros(B, self.d_model, device=device)

        if graph_batch is not None and (mg.sum() > 0):
            g_embed, _ = self.airway_gnn.encode_graph(graph_batch)
            z_g = self.proj_g(g_embed)
        else:
            z_g = torch.zeros(B, self.d_model, device=device)

        zc_tilde = mc * (z_c + self.p_c_obs) + (1.0 - mc) * self.p_c_miss
        zg_tilde = mg * (z_g + self.p_g_obs) + (1.0 - mg) * self.p_g_miss

        zc_upd = zc_tilde + paired * self.lam_c * self.gca_c2g(
            zc_tilde.unsqueeze(1), zg_tilde.unsqueeze(1)
        ).squeeze(1)
        zg_upd = zg_tilde + paired * self.lam_g * self.gca_g2c(
            zg_tilde.unsqueeze(1), zc_tilde.unsqueeze(1)
        ).squeeze(1)

        gate_logits = self.rel_gate(torch.cat([zc_upd, zg_upd, mc, mg], dim=-1))
        avail_mask = torch.cat([mc, mg], dim=-1) > 0.5
        gate_logits = gate_logits.masked_fill(~avail_mask, -1e9)
        alpha = F.softmax(gate_logits, dim=-1)

        consensus = alpha[:, 0:1] * zc_upd + alpha[:, 1:2] * zg_upd
        discordance = (alpha[:, 0:1] * zc_upd - alpha[:, 1:2] * zg_upd) * paired

        reg_idx = torch.where(
            (m_c > 0) & (m_g > 0), 2, torch.where(m_g > 0, 1, 0)
        ).long()
        z_fused = self.fused_norm(torch.cat([consensus, discordance], dim=-1) + self.p_regime(reg_idx))

        return {
            "clin_logits": self.clin_head(z_fused),
            "struct_logits": self.struct_head(z_fused),
            "student_clin_logits": self.student_clin_head(z_c),
            "aux_graph_logits": self.aux_graph_head(z_g),
            "z_c": z_c,
            "z_g": z_g,
            "alpha": alpha,
        }


def compute_multimodal_loss(
    out: Dict[str, torch.Tensor],
    y_clin: Optional[torch.Tensor] = None,
    y_struct: Optional[torch.Tensor] = None,
    m_c: Optional[torch.Tensor] = None,
    m_g: Optional[torch.Tensor] = None,
    beta_aux: float = 0.3,
    gamma_cont: float = 0.2,
    eta_kd: float = 0.4,
    kd_temp: float = 2.0,
) -> Dict[str, torch.Tensor]:
    """
    Asymmetric Multi-Objective Loss:
      L_total = L_CE(fused) + beta * L_aux + gamma * L_InfoNCE(paired) + eta * L_KD(student || sg(teacher))
    """
    device = out["clin_logits"].device
    zero = torch.tensor(0.0, device=device)

    loss_clin = F.cross_entropy(out["clin_logits"], y_clin) if y_clin is not None else zero
    loss_struct = F.cross_entropy(out["struct_logits"], y_struct) if y_struct is not None else zero

    loss_aux = zero
    if y_clin is not None and m_c is not None and (m_c > 0).any():
        idx_c = m_c > 0
        loss_aux = loss_aux + F.cross_entropy(out["student_clin_logits"][idx_c], y_clin[idx_c])
    if y_struct is not None and m_g is not None and (m_g > 0).any():
        idx_g = m_g > 0
        loss_aux = loss_aux + F.cross_entropy(out["aux_graph_logits"][idx_g], y_struct[idx_g])

    # Symmetric InfoNCE + Stop-Grad Cross-Modal KD exclusively on paired samples
    loss_cont = zero
    loss_kd = zero
    if m_c is not None and m_g is not None:
        paired_idx = (m_c > 0) & (m_g > 0)
        n_paired = int(paired_idx.sum().item())
        if n_paired >= 2:
            zc_n = F.normalize(out["z_c"][paired_idx], dim=-1)
            zg_n = F.normalize(out["z_g"][paired_idx], dim=-1)
            sim = (zc_n @ zg_n.T) / 0.1
            targets = torch.arange(n_paired, device=device)
            loss_cont = 0.5 * (F.cross_entropy(sim, targets) + F.cross_entropy(sim.T, targets))
        if n_paired >= 1:
            t_probs = F.softmax(out["clin_logits"][paired_idx].detach() / kd_temp, dim=-1)
            s_log_probs = F.log_softmax(out["student_clin_logits"][paired_idx] / kd_temp, dim=-1)
            kl = F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (kd_temp ** 2)
            cos = (1.0 - F.cosine_similarity(out["z_c"][paired_idx], out["z_g"][paired_idx].detach(), dim=-1)).mean()
            loss_kd = kl + 0.25 * cos

    total = loss_clin + loss_struct + beta_aux * loss_aux + gamma_cont * loss_cont + eta_kd * loss_kd
    return {
        "total": total,
        "loss_clin": loss_clin,
        "loss_struct": loss_struct,
        "loss_aux": loss_aux,
        "loss_cont": loss_cont,
        "loss_kd": loss_kd,
    }