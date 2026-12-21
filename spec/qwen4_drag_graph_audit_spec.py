import unittest

import numpy as np

from qwen4_drag_graph_audit import audit, edge_labels


class GraphAuditSpec(unittest.TestCase):
    def fixture(self):
        mobile = np.zeros((1, 32, 32), bool)
        mobile[0, 1, 1:4] = True
        parts = np.zeros_like(mobile, dtype=int)
        parts[0, 1, 1:4] = [1, 1, 2]
        flow = np.zeros((1, 4, 32, 32, 2))
        flow[:, :, 1, 1:4, 0] = [-8, -6, 10]
        return dict(
            ids=np.array(["scene"]),
            category=np.array(["test"]),
            point=np.zeros((1, 4, 2)),
            drag=np.tile([10.0, 0.0], (1, 4, 1)),
            flow=flow,
            object_mask=mobile,
            anchor_mask=np.zeros_like(mobile),
            part_ids=parts,
            edge_prob=np.full((1, 2, 32, 32), 0.5),
            edge_label=edge_labels(mobile, parts),
            pred=flow.copy(),
            baseline=np.zeros_like(flow),
            ablated=np.zeros_like(flow),
            gaussian=np.zeros_like(flow),
        )

    def test_known_field(self):
        result = audit(self.fixture(), k=1)["all"]
        self.assertEqual(result["true_links"], 1)
        self.assertEqual(result["opposed_cell_gestures"], 8)
        pred = result["methods"]["pred"]
        self.assertEqual(pred["mobile_mean_vector_error"], 0)
        self.assertEqual(pred["continuity_top_k_links"], 0)
        self.assertEqual(pred["opposed_predicted_negative"], 8)
        self.assertGreater(result["methods"]["baseline"]["continuity_all_links"], 0)

    def test_privileged_slider_axis_is_diagnostic_only(self):
        data = self.fixture()
        data["category"] = np.array(["slider"])
        data["pred"][..., 1] = 5
        stats = audit(data)["slider"]["methods"]["pred"]
        self.assertEqual(stats["mobile_mean_vector_error"], 5)
        self.assertEqual(stats["cross_rail"], 5)
        self.assertEqual(stats["oracle_axis_error"], 0)
        data["flow"][0, 1, 1, 1, 1] = 12
        with self.assertRaisesRegex(ValueError, "inconsistent slider"):
            audit(data)

    def test_corrupt_edge(self):
        data = self.fixture()
        data["edge_label"][0, 0, 1, 2] = 1
        with self.assertRaisesRegex(ValueError, "edge_label mismatch"):
            audit(data)


if __name__ == "__main__":
    unittest.main()
