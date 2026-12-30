import math
import unittest
from distances import (GeometryError, PairDistance, boundary_margin,
                       combine_distances, proximity_label, representative_distance,
                       measure_scene)

class DistanceTests(unittest.TestCase):
    def test_rep(self):
        self.assertAlmostEqual(representative_distance([0, 0, 0], [1, 2, 2]), 3)
    def test_labels_boundaries(self):
        for d, expected in [(0, 'danger'), (0.49999, 'danger'), (0.5, 'caution'),
                            (0.99999, 'caution'), (1.0, 'safe'), (2.0, 'safe')]:
            self.assertEqual(proximity_label(d), expected)
        self.assertEqual(boundary_margin(0.5), 0)
        self.assertEqual(boundary_margin(0.75), 0.25)
        self.assertIsNone(proximity_label(None))
    def test_attached_payload_wins(self):
        result = combine_distances([PairDistance(1.3, False, 'arm', 'torso')],
                                   [PairDistance(0.2, False, 'box', 'hand')],
                                   payload_attached=True, distance_rep_m=2.0)
        self.assertEqual(result.distance_min_m, 0.2)
        self.assertEqual(result.closest_component, 'box')
        self.assertEqual(result.proximity_label, 'danger')
    def test_detached_payload_ignored(self):
        result = combine_distances([PairDistance(1.3, False, 'arm', 'torso')],
                                   [PairDistance(0.2, False, 'box', 'hand')],
                                   payload_attached=False)
        self.assertEqual(result.distance_min_m, 1.3)
        self.assertIsNone(result.distance_payload_m)
    def test_collision_zero(self):
        result = combine_distances([PairDistance(0.03, True, 'gripper', 'hand')], [],
                                   payload_attached=False)
        self.assertEqual(result.distance_min_m, 0.0)
        self.assertTrue(result.collision)
    def test_missing_payload_null_gt(self):
        result = combine_distances([PairDistance(0.8, False, 'arm', 'torso')], [],
                                   payload_attached=True)
        self.assertIsNone(result.distance_min_m)
        self.assertIsNone(result.proximity_label)
    def test_missing_robot_null_gt(self):
        result = combine_distances([], [PairDistance(0.2, False, 'box', 'hand')],
                                   payload_attached=True)
        self.assertIsNone(result.distance_min_m)
    def test_invalid(self):
        for bad in [-1, float('nan'), float('inf')]:
            with self.assertRaises(GeometryError):
                proximity_label(bad)
        with self.assertRaises(GeometryError):
            representative_distance([1, 2], [0, 0, 0])
    def test_no_meshes_no_fabricated_gt(self):
        result = measure_scene([], [], payload_attached=False,
                               tcp_world_m=[0, 0, 0], pelvis_world_m=[1, 0, 0])
        self.assertEqual(result.distance_rep_m, 1)
        self.assertIsNone(result.distance_min_m)

if __name__ == '__main__':
    unittest.main()
