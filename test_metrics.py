import json
import unittest

import numpy as np

from example import phantom
from sinus_metrics import evaluate


class MetricsTest(unittest.TestCase):
    def setUp(self):
        self.ct = np.array([[[-501, -500, -300, 149, 150, 200, 201]]])
        self.labels = np.array([[[1, 1, 1, 2, 2, 2, 2]]])

    def run_case(self, prediction, ct=None, spacing=(2, 1, 0.5)):
        return evaluate("frontal", self.ct if ct is None else ct, prediction,
                        self.labels, self.labels, spacing)

    def test_ct_boundaries_and_volume(self):
        out = self.run_case(self.labels)
        m = out["regions"]["both"]["measurements"]["AI"]
        self.assertAlmostEqual(m["ml"], 0.007)
        self.assertAlmostEqual(m["air_ml"], 0.002)
        self.assertAlmostEqual(m["intermediate_ml"], 0.002)
        self.assertAlmostEqual(m["dense_ml"], 0.003)
        self.assertAlmostEqual(m["minus500_to_200_pct"], 500 / 7)
        self.assertAlmostEqual(m["nonair_pct"], 500 / 7)
        self.assertAlmostEqual(out["asymmetry_pct"]["AI"], 100 / 7)

    def test_known_disagreement(self):
        pred = self.labels.copy()
        pred[0, 0, 2] = 0
        row = self.run_case(pred)["regions"]["both"]["comparisons"]["AI-R1"]
        self.assertAlmostEqual(row["dice"], 12 / 13)
        self.assertAlmostEqual(row["iou"], 6 / 7)
        self.assertAlmostEqual(row["disputed_union_pct"], 100 / 7)
        self.assertAlmostEqual(row["disputed_nonair_pct"], 20)
        self.assertAlmostEqual(row["signed_volume_ml"], -0.001)

    def test_swapped_sides_are_visible(self):
        reg = self.run_case(3 - self.labels)["regions"]
        for side, expected in (("right", 0), ("left", 0), ("both", 1)):
            self.assertEqual(reg[side]["comparisons"]["AI-R1"]["dice"], expected)

    def test_absent_nonair(self):
        out = self.run_case(self.labels, ct=np.full_like(self.ct, -900))
        self.assertIsNone(out["regions"]["both"]["comparisons"]["AI-R1"]["disputed_nonair_pct"])
        json.dumps(out, allow_nan=False)

    def test_distance_units(self):
        a = np.array([[[1, 0, 2, 0]]])
        b = np.array([[[0, 1, 0, 2]]])
        out = evaluate("maxillary", np.zeros_like(a), a, b, b, (0.25, 1, 2))
        row = out["regions"]["both"]["comparisons"]["AI-R1"]
        self.assertEqual(row["hd95_mm"], 2)
        self.assertEqual(row["assd_mm"], 2)
        self.assertEqual(row["surface_1mm"], 0)

    def test_target_specific_output(self):
        for target in ("frontal", "maxillary"):
            data = evaluate(target, *phantom(target))
            self.assertEqual(data["target"], target)
            for region in data["regions"].values():
                self.assertEqual(set(region["comparisons"]), {"AI-R1", "AI-R2", "R1-R2"})
            json.dumps(data, allow_nan=False)

    def test_reject_invalid_masks(self):
        for mask in (self.labels * 2, self.labels > 0, self.labels[0],
                     self.labels.astype(float), np.zeros_like(self.labels)):
            with self.assertRaises(ValueError):
                self.run_case(mask)

    def test_reject_bad_spacing_or_image(self):
        for sp in ((1, 2), (1, 0, 1), (np.nan, 1, 1)):
            with self.assertRaises(ValueError):
                self.run_case(self.labels, spacing=sp)
        with self.assertRaises(ValueError):
            self.run_case(self.labels, ct=np.full(self.ct.shape, np.nan))


if __name__ == "__main__":
    unittest.main()
