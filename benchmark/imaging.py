"""Check whether a scan's voxel grid covers the atlas regions."""

from nibabel.affines import apply_affine
import numpy as np


def aal_hemispheres(region_ids, atlas_indices, atlas_labels):
    """Map atlas voxel values to left (0), right (1), or unpaired (-1)."""
    names = {int(index): label for index, label in zip(atlas_indices, atlas_labels, strict=True)}
    sides = {"L": 0, "R": 1}
    return [sides.get(names[int(region)].rsplit("_", 1)[-1], -1) for region in region_ids]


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
