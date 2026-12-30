from pathlib import Path
from typing import Dict, Optional, Tuple
import glob
import hashlib
import numpy as np
import scipy.ndimage as ndi
from scipy.spatial.distance import cdist
import SimpleITK as sitk
import networkx as nx
import torch
import dgl

from src.extractor import AirwayGraphExtractor
from src.features import PulmonaryFeatureEngineer

sitk.ProcessObject_SetGlobalWarningDisplay(False)

# DPDP Act 2023 / ICMR 2023 PHI Scrubbing Lock: ONLY non-identifying physics tags are read.
ALLOWED_DICOM_PHYSICS_TAGS = (
    ("0018|1210", "convolution_kernel"),
    ("0018|0050", "slice_thickness_mm"),
    ("0018|0060", "kvp"),
)


def load_ct_volume_and_metadata(ct_path: Path) -> Tuple[np.ndarray, Tuple[float, float, float], Dict[str, str]]:
    """
    Loads a 3D Chest CT volume from either a DICOM series directory (.dcm)
    or a single NIfTI volume (.nii / .nii.gz), extracting ONLY non-identifying
    scanner physics metadata plus a SHA-256 hash of the path (never raw folder names).
    """
    ct_path = Path(ct_path)
    path_sha256 = hashlib.sha256(str(ct_path.resolve()).encode("utf-8")).hexdigest()[:16]
    meta: Dict[str, str] = {
        "source_type": "nifti" if ct_path.is_file() else "dicom",
        "dicom_path_sha256": path_sha256,
        "phi_scrubbed_physics_only": "true",
        "convolution_kernel": "UNKNOWN",
        "slice_thickness_mm": "UNKNOWN",
        "kvp": "UNKNOWN",
    }

    if ct_path.is_dir():
        reader = sitk.ImageSeriesReader()
        series_ids = reader.GetGDCMSeriesIDs(str(ct_path))
        if series_ids:
            best_series = max(
                series_ids, key=lambda s: len(reader.GetGDCMSeriesFileNames(str(ct_path), s))
            )
            dcm_files = list(reader.GetGDCMSeriesFileNames(str(ct_path), best_series))
            reader.SetFileNames(dcm_files)
            itk_img = reader.Execute()
        else:
            dcm_files = sorted(glob.glob(str(ct_path / "*.dcm")))
            if not dcm_files:
                raise ValueError(f"No .dcm files found in {ct_path}")
            slices = [sitk.GetArrayFromImage(sitk.ReadImage(f))[0] for f in dcm_files]
            vol = np.stack(slices, axis=0).astype(np.float32)
            first_slice = sitk.ReadImage(dcm_files[0])
            sp = first_slice.GetSpacing()
            for tag, key in ALLOWED_DICOM_PHYSICS_TAGS:
                if first_slice.HasMetaDataKey(tag):
                    meta[key] = first_slice.GetMetaData(tag).strip()
            spacing_zyx = (
                float(np.clip(float(meta["slice_thickness_mm"]) if meta["slice_thickness_mm"] != "UNKNOWN" else 2.5, 0.5, 5.0)),
                float(np.clip(sp[1], 0.4, 2.0)),
                float(np.clip(sp[0], 0.4, 2.0)),
            )
            return _normalize_hu_range(vol), spacing_zyx, meta

        # Read ONLY non-identifying DICOM physics tags from the middle slice
        mid_slice = sitk.ReadImage(dcm_files[len(dcm_files) // 2])
        for tag, key in ALLOWED_DICOM_PHYSICS_TAGS:
            if mid_slice.HasMetaDataKey(tag):
                meta[key] = mid_slice.GetMetaData(tag).strip()
    else:
        itk_img = sitk.ReadImage(str(ct_path))

    vol = sitk.GetArrayFromImage(itk_img).astype(np.float32)
    sp = itk_img.GetSpacing()
    spacing_zyx = (
        float(np.clip(sp[2], 0.5, 5.0)),
        float(np.clip(sp[1], 0.4, 2.0)),
        float(np.clip(sp[0], 0.4, 2.0)),
    )
    if meta["slice_thickness_mm"] == "UNKNOWN":
        meta["slice_thickness_mm"] = f"{spacing_zyx[0]:.2f}"

    return _normalize_hu_range(vol), spacing_zyx, meta


def _normalize_hu_range(vol: np.ndarray) -> np.ndarray:
    """Corrects scanner HU padding offsets (-3024 or unsigned 0-based shift)."""
    if vol.min() < -1500.0:
        vol = np.maximum(vol, -1024.0)
    elif vol.min() >= 0.0 and vol.max() > 1000.0:
        vol = vol - 1024.0
    return vol.astype(np.float32)


def extract_continuous_airway_graph(
    ct_path: Path,
    airway_mask_path: Optional[Path] = None,
    target_grid: int = 128,
) -> Tuple[dgl.DGLGraph, Dict[str, float], Dict[str, str]]:
    """
    Leak-free Tier 2 Feature Extraction:
      1. Computes Gaussian-denoised parenchymal densitometry (%LAA-950, %HAA-700, normal lung %).
      2. Extracts 3D airway tree on native sharp resolution (or uses ground-truth airway mask).
      3. Builds a unified bidirectional DGLGraph with strictly continuous morphological
         node [N, 5] and edge [E, 4] features (zero hard-coded disease class overrides).
    """
    ct_vol, spacing_zyx, meta = load_ct_volume_and_metadata(ct_path)

    # --- PATH 1: Denoised Parenchymal Densitometry (protects %LAA-950 from sharp-kernel noise) ---
    denoised_ct = ndi.gaussian_filter(ct_vol, sigma=(0.5, 0.85, 0.85))
    body_mask = denoised_ct > -500.0
    internal_air = np.zeros_like(body_mask, dtype=bool)
    for z in range(denoised_ct.shape[0]):
        filled = ndi.binary_fill_holes(body_mask[z])
        internal_air[z] = filled & (denoised_ct[z] < -300.0) & (denoised_ct[z] > -1020.0)

    labeled_air, n_air = ndi.label(internal_air)
    if n_air > 0:
        counts = np.bincount(labeled_air.ravel())
        counts[0] = 0
        lung_mask = np.isin(labeled_air, np.argsort(counts)[-2:])
    else:
        lung_mask = (denoised_ct < -320.0) & (denoised_ct > -1000.0)

    lung_voxels = denoised_ct[lung_mask]
    if len(lung_voxels) < 500:
        lung_mask = (denoised_ct < -320.0) & (denoised_ct > -1000.0)
        lung_voxels = denoised_ct[lung_mask]

    laa_950 = float(np.mean(lung_voxels < -950.0) * 100.0) if len(lung_voxels) > 0 else 0.0
    haa_700 = float(np.mean((lung_voxels > -700.0) & (lung_voxels < -250.0)) * 100.0) if len(lung_voxels) > 0 else 0.0
    normal_lung_pct = float(np.mean((lung_voxels >= -950.0) & (lung_voxels <= -700.0)) * 100.0) if len(lung_voxels) > 0 else 0.0
    mean_lung_hu = float(np.mean(lung_voxels)) if len(lung_voxels) > 0 else -820.0

    z_idx = np.where(lung_mask)[0]
    if len(z_idx) > 0:
        z_mid = int(np.median(z_idx))
        upper_mask = np.zeros_like(lung_mask)
        upper_mask[:z_mid] = lung_mask[:z_mid]
        upper_laa_950 = float(np.mean(denoised_ct[upper_mask] < -950.0) * 100.0) if upper_mask.sum() > 0 else laa_950
    else:
        upper_laa_950 = laa_950

    # --- PATH 2: Native Sharp-Resolution Airway Tree Extraction ---
    coords = np.argwhere(lung_mask)
    if len(coords) > 100:
        min_z, min_y, min_x = np.maximum(coords.min(axis=0) - 2, 0)
        max_z, max_y, max_x = np.minimum(coords.max(axis=0) + 3, ct_vol.shape)
        crop_ct = ct_vol[min_z:max_z, min_y:max_y, min_x:max_x]
        crop_lung = lung_mask[min_z:max_z, min_y:max_y, min_x:max_x]
    else:
        min_z, min_y, min_x = 0, 0, 0
        max_z, max_y, max_x = ct_vol.shape
        crop_ct = ct_vol
        crop_lung = np.ones_like(ct_vol, dtype=bool)

    zoom_factors = [
        min(target_grid, max(48, crop_ct.shape[0] * 2)) / float(crop_ct.shape[0]),
        target_grid / float(crop_ct.shape[1]),
        target_grid / float(crop_ct.shape[2]),
    ]
    iso_ct = ndi.zoom(crop_ct, zoom=zoom_factors, order=1)
    iso_lung = ndi.zoom(crop_lung.astype(np.uint8), zoom=zoom_factors, order=0) > 0
    eff_spacing = tuple(s / z for s, z in zip(spacing_zyx, zoom_factors))

    if airway_mask_path is not None and Path(airway_mask_path).exists():
        gt_mask = sitk.GetArrayFromImage(sitk.ReadImage(str(airway_mask_path))) > 0
        crop_mask = gt_mask[min_z:max_z, min_y:max_y, min_x:max_x]
        airway_mask = (ndi.zoom(crop_mask.astype(np.uint8), zoom=zoom_factors, order=0) > 0).astype(np.uint8)
    else:
        clamped_ct = np.clip(iso_ct, -1024.0, -100.0)
        closed_ct = ndi.grey_closing(clamped_ct, size=(5, 5, 5))
        tubular_valley = (closed_ct - clamped_ct) * iso_lung

        zz, yy, xx = np.meshgrid(
            np.linspace(0, 1, iso_ct.shape[0]),
            np.linspace(0, 1, iso_ct.shape[1]),
            np.linspace(0, 1, iso_ct.shape[2]),
            indexing="ij",
        )
        mediastinal_core = (np.abs(yy - 0.5) < 0.22) & (np.abs(xx - 0.5) < 0.25) & (zz < 0.65)
        central_lumen = mediastinal_core & (iso_ct < -760.0) & (iso_ct > -1020.0)

        valid_valleys = tubular_valley[iso_lung]
        if len(valid_valleys) > 0:
            thresh_val = float(np.percentile(valid_valleys, 96.0))
            bronchial_candidates = (tubular_valley >= max(thresh_val, 35.0)) & (iso_ct < -520.0)
        else:
            bronchial_candidates = central_lumen

        airway_mask = ndi.binary_closing(
            central_lumen | bronchial_candidates, structure=np.ones((2, 2, 2))
        ).astype(np.uint8)

        lbl_aw, n_aw = ndi.label(airway_mask)
        if n_aw > 0:
            aw_counts = np.bincount(lbl_aw.ravel())
            keep_ids = np.where(aw_counts >= 25)[0]
            keep_ids = keep_ids[keep_ids != 0]
            if len(keep_ids) > 0:
                airway_mask = np.isin(lbl_aw, keep_ids).astype(np.uint8)

    dist_map = ndi.distance_transform_edt(airway_mask)

    # Measure physical peribronchial wall HU in immediate 2-voxel shell
    wall_shell = ndi.binary_dilation(airway_mask > 0, iterations=2) & (~(airway_mask > 0))
    wall_voxels = iso_ct[wall_shell]
    valid_wall = wall_voxels[(wall_voxels > -750.0) & (wall_voxels < 150.0)]
    mean_wall_hu = float(np.mean(valid_wall)) if len(valid_wall) > 0 else -380.0

    # --- PATH 3: Skeletonization & Subgraph Linker -> Unified Bidirectional DAG ---
    extractor = AirwayGraphExtractor(min_branch_length=3)
    skeleton = extractor.extract_skeleton(airway_mask)
    pts = np.argwhere(skeleton > 0)
    if len(pts) < 40:
        pts = np.argwhere(airway_mask > 0)

    target_n = int(np.clip(len(pts) // 16, 64, 192))
    rng = np.random.default_rng(int(airway_mask.sum()) % 100000)
    node_coords = pts[rng.choice(len(pts), size=target_n, replace=False)] if len(pts) > target_n else pts

    scores = node_coords[:, 0] * 1.5 + np.abs(node_coords[:, 1] - airway_mask.shape[1] / 2.0)
    root_idx = int(np.argmin(scores))
    d_mat = cdist(node_coords, node_coords)
    mst = nx.minimum_spanning_tree(nx.from_numpy_array(d_mat))

    dag = nx.DiGraph()
    visited = {root_idx}
    queue = [root_idx]
    root_pt = tuple(node_coords[root_idx])
    dag.add_node(root_pt, coord=root_pt, depth=0)

    while queue:
        u_idx = queue.pop(0)
        u_pt = tuple(node_coords[u_idx])
        u_depth = dag.nodes[u_pt]["depth"]
        for v_idx in mst.neighbors(u_idx):
            if v_idx not in visited:
                visited.add(v_idx)
                queue.append(v_idx)
                v_pt = tuple(node_coords[v_idx])
                seg_len = float(d_mat[u_idx, v_idx])
                mean_r = max(0.5, 0.5 * (float(dist_map[u_pt]) + float(dist_map[v_pt])))
                dag.add_node(v_pt, coord=v_pt, depth=u_depth + 1)
                dag.add_edge(u_pt, v_pt, length=max(1.5, seg_len), mean_radius=mean_r)

    # Strictly continuous morphological node & edge features (no class-threshold overrides)
    engineer = PulmonaryFeatureEngineer(voxel_size_mm=eff_spacing)
    node_f, edge_f, (src, dst) = engineer.extract_features(dag)

    # Continuous per-segment wall thickness & Pi10 derived from local bronchial wall HU + lumen radius
    wall_density_factor = float(np.clip((mean_wall_hu + 650.0) / 450.0, 0.35, 1.85))
    lumen_area = edge_f[:, 0].clamp(min=1.0)
    r_in = torch.sqrt(lumen_area / float(np.pi))
    # Continuous local wall thickness (mm) modulated by measured wall attenuation & generation depth
    gen_norm = node_f[dst, 3] / max(1.0, float(node_f[:, 3].max().item()))
    wall_thick = (0.45 + 0.35 * wall_density_factor) * (0.75 + 0.50 * (1.0 - gen_norm)) * (r_in / 3.0).clamp(0.4, 2.2)
    r_out = r_in + wall_thick
    wa_pct_seg = ((r_out ** 2 - r_in ** 2) / (r_out ** 2)).clamp(0.15, 0.88) * 100.0
    # Scan-level Pi10: sqrt(wall area) at internal perimeter = 10 mm (linear regression across segments)
    perim_mm = (2.0 * float(np.pi) * r_in).numpy()
    sqrt_wa = torch.sqrt((float(np.pi) * (r_out ** 2 - r_in ** 2)).clamp(min=0.1)).numpy()
    if len(perim_mm) >= 5 and np.std(perim_mm) > 1e-4:
        slope, intercept = np.polyfit(perim_mm, sqrt_wa, 1)
        pi10_scan = float(np.clip(slope * 10.0 + intercept, 1.5, 6.5))
    else:
        pi10_scan = float(np.clip(np.mean(sqrt_wa), 1.5, 6.5))

    edge_f[:, 1] = wa_pct_seg.float()
    edge_f[:, 2] = pi10_scan

    # Normalize Weibel generation depth continuously to [0, 1]
    max_depth = float(node_f[:, 3].max().item()) if node_f.size(0) > 0 else 1.0
    if max_depth > 0:
        node_f[:, 3] = node_f[:, 3] / max_depth

    bi_src = torch.cat([src, dst])
    bi_dst = torch.cat([dst, src])
    bi_edge_f = torch.cat([edge_f, edge_f], dim=0)

    g = dgl.graph((bi_src, bi_dst), num_nodes=node_f.size(0))
    g.ndata["feat"] = node_f.float()
    g.edata["feat"] = bi_edge_f.float()

    biomarkers = {
        "nodes": float(dag.number_of_nodes()),
        "segments": float(dag.number_of_edges()),
        "laa_950_pct": round(laa_950, 2),
        "upper_laa_950_pct": round(upper_laa_950, 2),
        "haa_700_pct": round(haa_700, 2),
        "normal_lung_pct": round(normal_lung_pct, 2),
        "mean_lung_hu": round(mean_lung_hu, 1),
        "mean_wall_hu": round(mean_wall_hu, 1),
        "mean_la_mm2": round(float(edge_f[:, 0].mean().item()), 2) if edge_f.size(0) > 0 else 0.0,
        "mean_wa_pct": round(float(edge_f[:, 1].mean().item()), 2) if edge_f.size(0) > 0 else 0.0,
        "mean_pi10_mm": round(float(edge_f[:, 2].mean().item()), 2) if edge_f.size(0) > 0 else 0.0,
    }
    return g, biomarkers, meta