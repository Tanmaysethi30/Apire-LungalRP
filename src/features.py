import numpy as np
import torch
import networkx as nx

class PulmonaryFeatureEngineer:
    def __init__(self, voxel_size_mm: tuple = (0.75, 0.75, 0.75)):
        self.voxel_size = np.array(voxel_size_mm)

    def extract_features(self, dag: nx.DiGraph) -> tuple:
        node_list = list(dag.nodes())
        node_to_idx = {node: i for i, node in enumerate(node_list)}
        N = len(node_list)

        node_coords = np.array([dag.nodes[n]['coord'] for n in node_list], dtype=np.float32)
        if N > 1:
            min_c = node_coords.min(axis=0)
            max_c = node_coords.max(axis=0)
            range_c = np.where((max_c - min_c) == 0, 1.0, max_c - min_c)
            norm_coords = (node_coords - min_c) / range_c
        else:
            norm_coords = np.zeros((N, 3), dtype=np.float32)

        node_feats = []
        for i, n in enumerate(node_list):
            depth = float(dag.nodes[n].get('depth', 0))
            successors = list(dag.successors(n))
            if len(successors) >= 2:
                v1 = np.array(dag.nodes[successors[0]]['coord']) - np.array(dag.nodes[n]['coord'])
                v2 = np.array(dag.nodes[successors[1]]['coord']) - np.array(dag.nodes[n]['coord'])
                n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                angle = np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)) if n1 > 0 and n2 > 0 else 0.0
            else:
                angle = 0.0
            node_feats.append([norm_coords[i, 0], norm_coords[i, 1], norm_coords[i, 2], depth, angle])

        src_list, dst_list = [], []
        edge_feats = []
        for u, v, data in dag.edges(data=True):
            src_list.append(node_to_idx[u])
            dst_list.append(node_to_idx[v])

            radius_mm = data.get('mean_radius', 1.0) * self.voxel_size.mean()
            length_mm = data.get('length', 1.0) * self.voxel_size.mean()

            la = np.pi * (radius_mm ** 2)
            t_mm = 0.25 * radius_mm + 0.35
            wa = np.pi * ((radius_mm + t_mm) ** 2) - la
            wa_pct = (wa / (wa + la)) * 100.0

            r_10 = 10.0 / (2.0 * np.pi)
            t_10 = 0.25 * r_10 + 0.35
            wa_at_10 = np.pi * ((r_10 + t_10) ** 2) - np.pi * (r_10 ** 2)
            pi10 = np.sqrt(wa_at_10)

            edge_feats.append([la, wa_pct, pi10, length_mm])

        node_tensor = torch.tensor(node_feats, dtype=torch.float32)
        edge_tensor = torch.tensor(edge_feats, dtype=torch.float32) if edge_feats else torch.zeros((0, 4), dtype=torch.float32)
        edge_index = (torch.tensor(src_list, dtype=torch.int64), torch.tensor(dst_list, dtype=torch.int64))

        return node_tensor, edge_tensor, edge_index