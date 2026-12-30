import numpy as np
import scipy.ndimage as ndi
from skimage.morphology import skeletonize
import networkx as nx

class AirwayGraphExtractor:
    def __init__(self, min_branch_length: int = 4):
        self.min_branch_length = min_branch_length
        self.offsets = np.array([
            [dz, dy, dx]
            for dz in [-1, 0, 1]
            for dy in [-1, 0, 1]
            for dx in [-1, 0, 1]
            if not (dz == 0 and dy == 0 and dx == 0)
        ])

    def extract_skeleton(self, binary_mask: np.ndarray) -> np.ndarray:
        closed_mask = ndi.binary_closing(binary_mask, structure=np.ones((3, 3, 3)))
        skeleton = skeletonize(closed_mask)
        return skeleton.astype(np.uint8)

    def compute_distance_transform(self, binary_mask: np.ndarray) -> np.ndarray:
        return ndi.distance_transform_edt(binary_mask)

    def _get_neighbors(self, coord: tuple, skeleton: np.ndarray) -> list:
        z, y, x = coord
        neighbors = []
        d, h, w = skeleton.shape
        for dz, dy, dx in self.offsets:
            nz, ny, nx = z + dz, y + dy, x + dx
            if 0 <= nz < d and 0 <= ny < h and 0 <= nx < w:
                if skeleton[nz, ny, nx] == 1:
                    neighbors.append((nz, ny, nx))
        return neighbors

    def skeleton_to_networkx(self, skeleton: np.ndarray, dist_map: np.ndarray) -> nx.DiGraph:
        coords = np.argwhere(skeleton == 1)
        if len(coords) == 0:
            return nx.DiGraph()

        coord_set = set(map(tuple, coords))
        degrees = {c: len(self._get_neighbors(c, skeleton)) for c in coord_set}
        critical_points = {c for c, deg in degrees.items() if deg != 2}
        if not critical_points:
            return nx.DiGraph()

        trachea_inlet = min(critical_points, key=lambda c: c[0])
        graph = nx.Graph()
        visited_segments = set()

        for cp in critical_points:
            for neighbor in self._get_neighbors(cp, skeleton):
                path = [cp, neighbor]
                current, prev = neighbor, cp

                while current not in critical_points:
                    next_candidates = [n for n in self._get_neighbors(current, skeleton) if n != prev]
                    if not next_candidates:
                        break
                    prev = current
                    current = next_candidates[0]
                    path.append(current)

                edge_key = (path[0], path[-1])
                rev_edge = (path[-1], path[0])

                if edge_key not in visited_segments and rev_edge not in visited_segments:
                    radii = [dist_map[pt] for pt in path]
                    mean_radius = float(np.mean(radii)) if radii else 1.0

                    graph.add_node(path[0], coord=path[0])
                    graph.add_node(path[-1], coord=path[-1])
                    graph.add_edge(path[0], path[-1], 
                                   length=len(path), 
                                   mean_radius=mean_radius)
                    visited_segments.add(edge_key)

        pruned = self._prune_spurs(graph, trachea_inlet)
        return self._orient_tree(pruned, trachea_inlet)

    def _prune_spurs(self, graph: nx.Graph, root: tuple) -> nx.Graph:
        changed = True
        while changed:
            changed = False
            leaves = [n for n in graph.nodes() if graph.degree(n) == 1 and n != root]
            for leaf in leaves:
                nbr = list(graph.neighbors(leaf))[0]
                if graph.get_edge_data(leaf, nbr)['length'] < self.min_branch_length:
                    graph.remove_node(leaf)
                    changed = True
        return graph

    def _orient_tree(self, graph: nx.Graph, root: tuple) -> nx.DiGraph:
        dag = nx.DiGraph()
        if root not in graph:
            return dag

        visited = {root}
        queue = [root]
        dag.add_node(root, coord=graph.nodes[root]['coord'], depth=0)

        while queue:
            parent = queue.pop(0)
            parent_depth = dag.nodes[parent]['depth']
            for nbr in graph.neighbors(parent):
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append(nbr)
                    edge_data = graph.get_edge_data(parent, nbr)
                    dag.add_node(nbr, coord=graph.nodes[nbr]['coord'], depth=parent_depth + 1)
                    dag.add_edge(parent, nbr, **edge_data)
        return dag