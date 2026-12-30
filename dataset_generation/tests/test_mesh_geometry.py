"""Analytic cube checks for the project's optional python-fcl mesh backend.

Run: PYTHONPATH=data_tools python3 -m unittest discover -s tests -p 'test_*.py' -v
"""
import importlib.util
import unittest

from distances import Mesh, mesh_pair_distance, measure_scene


def cube(name, center, size=1.0):
    """Closed outward-facing triangular cube, in world metres."""
    cx, cy, cz = center
    h = size / 2.0
    v = [(cx + dx*h, cy + dy*h, cz + dz*h) for dx,dy,dz in
         [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
          (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
    f = [(0,2,1),(0,3,2), (4,5,6),(4,6,7),
         (0,1,5),(0,5,4), (1,2,6),(1,6,5),
         (2,3,7),(2,7,6), (3,0,4),(3,4,7)]
    return Mesh(name, v, f)


@unittest.skipUnless(importlib.util.find_spec('numpy') and importlib.util.find_spec('fcl'),
                     'numpy/python-fcl not installed: mesh tests cannot run')
class MeshGeometryTests(unittest.TestCase):
    def test_known_surface_gaps(self):
        robot = cube('robot_link', (0, 0, 0))
        for gap in (0.3, 0.8, 1.5):
            with self.subTest(gap=gap):
                human = cube('human_torso', (1.0 + gap, 0, 0))
                result = mesh_pair_distance(robot, human)
                self.assertAlmostEqual(result.distance_m, gap, places=5)
                self.assertFalse(result.collision)

    def test_intersection(self):
        robot = cube('robot_link', (0, 0, 0))
        human = cube('human_torso', (0.8, 0, 0))
        result = mesh_pair_distance(robot, human)
        self.assertTrue(result.collision, 'FCL did not report intersecting cube surfaces')
        self.assertEqual(result.distance_m, 0.0)

    def test_closest_robot_component(self):
        near = cube('gripper', (0, 0, 0))
        far = cube('arm_link', (-3, 0, 0))
        human = cube('human_torso', (1.3, 0, 0))
        result = measure_scene([far, near], [human], payload_attached=False)
        self.assertAlmostEqual(result.distance_min_m, 0.3, places=5)
        self.assertEqual(result.closest_component, 'gripper')
        self.assertEqual(result.proximity_label, 'danger')

    def test_attached_payload_changes_ground_truth(self):
        robot = cube('arm_link', (0, 0, 0))
        payload = cube('box', (1.0, 0, 0))
        human = cube('human_torso', (2.3, 0, 0))
        attached = measure_scene([robot], [human], payload_meshes=[payload], payload_attached=True)
        detached = measure_scene([robot], [human], payload_meshes=[payload], payload_attached=False)
        self.assertAlmostEqual(attached.distance_min_m, 0.3, places=5)
        self.assertEqual(attached.closest_component, 'box')
        self.assertAlmostEqual(detached.distance_min_m, 1.3, places=5)
        self.assertEqual(detached.proximity_label, 'safe')


if __name__ == '__main__':
    unittest.main()
