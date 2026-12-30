import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import dgl.nn.pytorch as dglnn

class EdgeConditionedGATLayer(nn.Module):
    """
    Fuses both node states and edge morphological biomarkers (LA, WA%, Pi10, Length)
    into the message vector AND the multi-neighbor attention mechanism.
    """
    def __init__(self, in_node_feats: int, in_edge_feats: int, out_feats: int):
        super().__init__()
        self.node_proj = nn.Linear(in_node_feats, out_feats, bias=False)
        self.edge_proj = nn.Linear(in_edge_feats, out_feats, bias=False)
        self.msg_proj = nn.Linear(2 * out_feats, out_feats)
        self.attn_vec = nn.Linear(3 * out_feats, 1, bias=False)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def edge_attention(self, edges):
        concat_h = torch.cat([edges.src['h_proj'], edges.dst['h_proj'], edges.data['e_proj']], dim=1)
        score = self.leaky_relu(self.attn_vec(concat_h))
        # Fuse source node and edge morphology into the transmitted message
        msg = F.elu(self.msg_proj(torch.cat([edges.src['h_proj'], edges.data['e_proj']], dim=1)))
        return {'score': score, 'msg': msg}

    def message_func(self, edges):
        return {'msg': edges.data['msg'], 'score': edges.data['score']}

    def reduce_func(self, nodes):
        alpha = F.softmax(nodes.mailbox['score'], dim=1)
        h_new = torch.sum(alpha * nodes.mailbox['msg'], dim=1)
        return {'h_new': h_new}

    def forward(self, g: dgl.DGLGraph, node_feats: torch.Tensor, edge_feats: torch.Tensor):
        with g.local_scope():
            g.ndata['h_proj'] = self.node_proj(node_feats)
            g.edata['e_proj'] = self.edge_proj(edge_feats)
            g.apply_edges(self.edge_attention)
            g.update_all(self.message_func, self.reduce_func)
            return g.ndata['h_new']

class PulmonaryAirwayGNN(nn.Module):
    def __init__(self, node_in_dim: int = 5, edge_in_dim: int = 4, hidden_dim: int = 64, num_classes: int = 4, dropout: float = 0.2):
        super().__init__()
        self.node_bn = nn.BatchNorm1d(node_in_dim)
        self.edge_bn = nn.BatchNorm1d(edge_in_dim)

        self.gat1 = EdgeConditionedGATLayer(node_in_dim, edge_in_dim, hidden_dim)
        self.sage1 = dglnn.SAGEConv(hidden_dim, hidden_dim, aggregator_type='mean')
        self.gat2 = EdgeConditionedGATLayer(hidden_dim, edge_in_dim, hidden_dim)
        self.sage2 = dglnn.SAGEConv(hidden_dim, hidden_dim, aggregator_type='mean')

        self.dropout = nn.Dropout(dropout)
        self.gap_gate = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        self.attn_pooling = dglnn.GlobalAttentionPooling(self.gap_gate)
        self.sum_pooling = dglnn.SumPooling()  # Captures global node volume / pruning severity

        # Combines Attention-Weighted Embedding + Scaled Sum Embedding
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, g: dgl.DGLGraph, node_feats: torch.Tensor, edge_feats: torch.Tensor, return_attention: bool = False):
        h = self.node_bn(node_feats)
        e = self.edge_bn(edge_feats) if edge_feats.size(0) > 0 else edge_feats

        h1 = F.elu(self.gat1(g, h, e))
        h1 = F.elu(self.sage1(g, h1)) + h1
        h1 = self.dropout(h1)

        h2 = F.elu(self.gat2(g, h1, e))
        h2 = F.elu(self.sage2(g, h2)) + h2
        h2 = self.dropout(h2)

        node_weights = self.gap_gate(h2)
        attn_embed = self.attn_pooling(g, h2)
        # Normalize sum pooling by typical node count (~60) so pruning differences are explicit
        topo_embed = self.sum_pooling(g, h2) / 60.0

        graph_embed = torch.cat([attn_embed, topo_embed], dim=1)
        logits = self.classifier(graph_embed)

        if return_attention:
            return logits, node_weights
        return logits