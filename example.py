"""Artificial arrays only. The numbers printed here are not clinical results."""

import numpy as np

from sinus_metrics import evaluate


def phantom(target):
    # Artificial ellipsoids. Axis order and spacing are both (z, y, x).
    z, y, x = np.indices((24, 40, 60))
    rz, ry, rx = {"frontal": (5, 6, 11), "maxillary": (9, 14, 12)}[target]
    labels = np.zeros(x.shape, dtype=np.uint8)
    for code, cx in [(1, 15), (2, 44)]:
        radius = ((z - 12) / rz) ** 2 + ((y - 20) / ry) ** 2 + ((x - cx) / rx) ** 2
        labels[radius <= 1] = code
    hu = np.full(x.shape, 310, dtype=np.int16)
    hu[labels > 0] = -850
    hu[(labels == 2) & (y >= 22)] = 35
    ai = np.roll(labels, 1, axis=2)
    second = labels.copy()
    second[(labels == 2) & (y > 20 + 0.75 * ry)] = 0
    return hu, ai, labels, second, (1.0, 0.5, 0.5)


if __name__ == "__main__":
    print("SYNTHETIC EXAMPLES ONLY")
    for target in ("frontal", "maxillary"):
        results = evaluate(target, *phantom(target))
        print(target.upper())
        for region, row in results["regions"].items():
            print(region, "AI volume (mL):", round(row["measurements"]["AI"]["ml"], 4))
            for pair, comparison in row["comparisons"].items():
                print(" ", pair, "Dice:", round(comparison["dice"], 4),
                      "HD95 (mm):", round(comparison["hd95_mm"], 4))
