"""Check whether a scan's voxel grid covers the atlas regions."""

from nibabel.affines import apply_affine
import numpy as np


def aal_hemispheres(region_ids, atlas_indices, atlas_labels):
    """Map atlas voxel values to left (0), right (1), or unpaired (-1)."""
    names = {int(index): label for index, label in zip(atlas_indices, atlas_labels, strict=True)}
    sides = {"L": 0, "R": 1}
    return [sides.get(names[int(region)].rsplit("_", 1)[-1], -1) for region in region_ids]


def aal_homologous_pairs(region_ids, atlas_indices, atlas_labels):
    """Assign the same pair ID to ROI_L and ROI_R; leave unpaired regions at -1."""
    names = {int(index): label for index, label in zip(atlas_indices, atlas_labels, strict=True)}
    regions = [names[int(region)].rpartition("_") for region in region_ids]
    left = {stem for stem, _, side in regions if side == "L"}
    right = {stem for stem, _, side in regions if side == "R"}
    pair_ids = {stem: index for index, stem in enumerate(sorted(left & right))}
    return [pair_ids.get(stem, -1) if side in {"L", "R"} else -1 for stem, _, side in regions]


def uncovered_regions(scan, atlas_affine, region_voxels, voxel_labels):
    if len(scan.shape) != 3 and scan.shape[3:] != (1,):
        raise ValueError(f"Expected one structural volume, got shape {scan.shape}")

    atlas_to_scan = np.linalg.solve(scan.affine, atlas_affine)
    scan_voxels = apply_affine(atlas_to_scan, region_voxels)
    # Allow rounding error when equivalent NIfTI affines are stored at different precision.
    tolerance = 1e-5
    upper = np.asarray(scan.shape[:3]) - 1
    inside = ((scan_voxels >= -tolerance) & (scan_voxels <= upper + tolerance)).all(axis=1)
    return np.unique(voxel_labels[~inside]).astype(int).tolist()
