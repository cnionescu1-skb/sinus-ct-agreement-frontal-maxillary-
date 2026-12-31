"""Selected frontal and maxillary CT evaluation metrics. No file IO or inference."""

from itertools import combinations

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree


def _check(hu, labels, spacing_mm):
    ct = np.asarray(hu)
    sp = np.asarray(spacing_mm, dtype=float)
    if ct.ndim != 3 or ct.dtype.kind not in "iuf" or not np.isfinite(ct).all():
        raise ValueError("Supply finite 3D CT values in Hounsfield units.")
    if sp.shape != (3,) or not np.isfinite(sp).all() or (sp <= 0).any():
        raise ValueError("Expected three positive spacings in array-axis order (mm).")
    for x in labels.values():
        if x.shape != ct.shape or x.dtype.kind not in "iu":
            raise ValueError("Each integer label map must match the 3D CT shape.")
        if not np.isin(x, (0, 1, 2)).all() or not (x == 1).any() or not (x == 2).any():
            raise ValueError("Expected bilateral labels: 1 = right, 2 = left; 0 = background.")
    return ct, sp


def _measure(h, unit):
    """h is the array of native CT values selected by one contour."""
    return {
        "ml": h.size * unit,
        "air_ml": int((h < -300).sum()) * unit,
        "intermediate_ml": int(((h >= -300) & (h < 150)).sum()) * unit,
        "dense_ml": int((h >= 150).sum()) * unit,
        "nonair_pct": 100 * float((h >= -300).mean()),
        "minus500_to_200_pct": 100 * float(((h >= -500) & (h <= 200)).mean()),
    }


def _distance_metrics(a, b, sp):
    # Six-connected erosion; use voxel centres in physical millimetres.
    pa, pb = (np.argwhere(x & ~binary_erosion(x)) * sp for x in (a, b))
    ab = cKDTree(pb).query(pa)[0]
    ba = cKDTree(pa).query(pb)[0]
    return {
        "hd95_mm": float(max(np.percentile(ab, 95), np.percentile(ba, 95))),
        "assd_mm": float((ab.mean() + ba.mean()) / 2),
        "surface_1mm": float(((ab <= 1).sum() + (ba <= 1).sum()) / (ab.size + ba.size)),
    }


def _compare(a, b, ct, ma, mb, sp):
    union = a | b
    different = a ^ b
    nonair = union & (ct >= -300)
    numerator = int((different & nonair).sum())
    denominator = int(nonair.sum())
    overlap = int((a & b).sum())
    return {
        "dice": 2 * overlap / (int(a.sum()) + int(b.sum())),
        "iou": overlap / int(union.sum()),
        "signed_volume_ml": ma["ml"] - mb["ml"],
        "abs_nonair_pp": abs(ma["nonair_pct"] - mb["nonair_pct"]),
        "disputed_union_pct": 100 * int(different.sum()) / int(union.sum()),
        "disputed_nonair_pct": 100 * numerator / denominator if denominator else None,
        **_distance_metrics(a, b, sp),
    }


def evaluate(target, hu, prediction, reader1, reader2, spacing_mm):
    """Evaluate one scan and one target; inputs must already be on the same grid.

    Right/left describe the patient. Both is the pooled foreground, not the
    average of the two side scores. The caller must check physical alignment.
    """
    if target not in ("frontal", "maxillary"):
        raise ValueError("Use 'frontal' or 'maxillary' separately.")
    labels = {"AI": np.asarray(prediction), "R1": np.asarray(reader1), "R2": np.asarray(reader2)}
    ct, sp = _check(hu, labels, spacing_mm)
    unit = float(sp.prod()) / 1000
    report = {"target": target, "regions": {}}
    for side, index in (("right", 1), ("left", 2), ("both", None)):
        masks = {k: (v > 0 if index is None else v == index) for k, v in labels.items()}
        measures = {k: _measure(ct[m], unit) for k, m in masks.items()}
        pairs = {
            f"{i}-{j}": _compare(masks[i], masks[j], ct, measures[i], measures[j], sp)
            for i, j in combinations(masks, 2)
        }
        report["regions"][side] = {"measurements": measures, "comparisons": pairs}
    regions = report["regions"]
    report["asymmetry_pct"] = {}
    for key in labels:
        right, left = (regions[s]["measurements"][key]["ml"] for s in ("right", "left"))
        report["asymmetry_pct"][key] = 100 * abs(right - left) / (right + left)
    return report
