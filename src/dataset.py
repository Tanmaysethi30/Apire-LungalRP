import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
import networkx as nx
import dgl
import SimpleITK as sitk

from src.extractor import AirwayGraphExtractor
from src.features import PulmonaryFeatureEngineer

class SyntheticPulmonaryCohort(Dataset):
    """
    Generates realistic 3D patient airway trees across 4 clinical phenotypes:
    0: Healthy Control (Complete branching, normal lumen & wall parameters)
    1: COPD - Emphysema-Predominant (Severe upper-lobe pruning, mild wall thickening)
    2: COPD - Airway-Predominant / Bronchitis (Moderate mucus-plug dropouts, high Pi10 & WA%)
    3: Severe Asthma (Preserved topology, severe global luminal narrowing & highest WA%/Pi10)
    """
    def __init__(self, samples_per_class: int = 120):
        self.graphs, self.labels = [], []
        engineer = PulmonaryFeatureEngineer()

        for disease_class in range(4):
            for _ in range(samples_per_class):
                g_nx = nx.DiGraph()
                g_nx.add_node(0, coord=(0.5, 0.5, 0.5), depth=0)
                current_layer = [0]
                node_counter = 1

                for gen in range(1, 6):
                    next_layer = []
                    for parent in current_layer:
                        p_coord = g_nx.nodes[parent]['coord']

                        # Class 1 (COPD-Emphysema): Severe pruning in upper lobes (z > 0.52)
                        if disease_class == 1 and gen >= 3 and p_coord[0] > 0.52:
                            if np.random.rand() < 0.75:
                                continue

                        # Class 2 (COPD-Bronchitis): Random distal mucus plugging across lobes
                        if disease_class == 2 and gen >= 4:
                            if np.random.rand() < 0.40:
                                continue

                        for b_idx in [-1, 1]:
                            # Generation 1 splits into Upper Lobe (+z) and Lower Lobe (-z) pathways
                            z_dir = b_idx if gen == 1 else np.random.choice([-1, 1])
                            dz = (0.16 / gen) * z_dir + np.random.normal(0, 0.015)
                            dy = (0.22 / gen) * b_idx + np.random.normal(0, 0.015)
                            dx = (0.14 / gen) * b_idx + np.random.normal(0, 0.015)

                            c_coord = (
                                float(np.clip(p_coord[0] + dz, 0.0, 1.0)),
                                float(np.clip(p_coord[1] + dy, 0.0, 1.0)),
                                float(np.clip(p_coord[2] + dx, 0.0, 1.0))
                            )
                            g_nx.add_node(node_counter, coord=c_coord, depth=gen)
                            # Taper mean radius with generation depth
                            base_radius = max(0.8, 5.0 * (0.72 ** gen) + np.random.normal(0, 0.1))
                            g_nx.add_edge(parent, node_counter, 
                                          length=np.random.uniform(6.0, 14.0),
                                          mean_radius=base_radius)
                            next_layer.append(node_counter)
                            node_counter += 1
                    current_layer = next_layer

                node_f, edge_f, (src, dst) = engineer.extract_features(g_nx)
                E = edge_f.size(0)
                if E > 0:
                    if disease_class == 0:     # Healthy Control
                        edge_f[:, 0] *= np.random.uniform(1.15, 1.35)
                        edge_f[:, 1] = torch.normal(71.0, 1.5, size=(E,))
                        edge_f[:, 2] = torch.normal(3.81, 0.06, size=(E,))
                    elif disease_class == 1:   # COPD-Emphysema
                        edge_f[:, 0] *= np.random.uniform(0.80, 0.95)
                        edge_f[:, 1] = torch.normal(67.5, 2.0, size=(E,))
                        edge_f[:, 2] = torch.normal(3.89, 0.08, size=(E,))
                    elif disease_class == 2:   # COPD-Bronchitis
                        edge_f[:, 0] *= np.random.uniform(0.65, 0.80)
                        edge_f[:, 1] = torch.normal(62.9, 2.5, size=(E,))
                        edge_f[:, 2] = torch.normal(4.12, 0.10, size=(E,))
                    elif disease_class == 3:   # Severe Asthma
                        edge_f[:, 0] *= np.random.uniform(0.45, 0.60)
                        edge_f[:, 1] = torch.normal(76.2, 1.8, size=(E,))
                        edge_f[:, 2] = torch.normal(4.03, 0.08, size=(E,))

                # Make graph bidirectional (Inspiratory + Expiratory message passing)
                bi_src = torch.cat([src, dst])
                bi_dst = torch.cat([dst, src])
                bi_edge_f = torch.cat([edge_f, edge_f], dim=0)

                dgl_g = dgl.graph((bi_src, bi_dst), num_nodes=node_f.size(0))
                dgl_g.ndata['feat'] = node_f
                dgl_g.edata['feat'] = bi_edge_f

                self.graphs.append(dgl_g)
                self.labels.append(disease_class)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.graphs[idx], self.labels[idx]

def collate_pulmonary_graphs(batch):
    graphs, labels = zip(*batch)
    return dgl.batch(graphs), torch.tensor(labels, dtype=torch.long)