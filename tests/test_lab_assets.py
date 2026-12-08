"""USD cache repair checks; requires the pxr modules from Isaac Sim."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

from host_lab.assets import clean_empty_visual_references


@unittest.skipUnless(importlib.util.find_spec("pxr"), "Isaac Sim USD Python modules are not available")
class AssetTests(unittest.TestCase):
    def test_only_dangling_visuals_on_empty_links_are_removed(self):
        from pxr import Sdf

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "configuration").mkdir()
            urdf = root / "robot.urdf"
            urdf.write_text('<robot name="robot"><link name="empty"/><link name="visible"><visual/></link></robot>')
            path = root / "configuration/robot_base.usd"
            layer = Sdf.Layer.CreateNew(str(path))
            empty_visual = Sdf.CreatePrimInLayer(layer, "/robot/empty/visuals")
            visible_visual = Sdf.CreatePrimInLayer(layer, "/robot/visible/visuals")
            collider = Sdf.CreatePrimInLayer(layer, "/robot/empty/collisions")
            invalid_visual = Sdf.Reference(primPath="/visuals/empty")
            real_visual = Sdf.Reference(primPath="/visuals/visible")
            collision_reference = Sdf.Reference(primPath="/colliders/empty")
            empty_visual.referenceList.prependedItems = [invalid_visual]
            visible_visual.referenceList.prependedItems = [real_visual]
            collider.referenceList.prependedItems = [collision_reference]
            Sdf.CreatePrimInLayer(layer, "/visuals/visible")
            layer.Save()
            self.assertEqual(clean_empty_visual_references(root / "robot.usd", urdf), 1)
            self.assertEqual(empty_visual.referenceList.GetAppliedItems(), ())
            self.assertEqual(visible_visual.referenceList.GetAppliedItems(), (real_visual,))
            self.assertEqual(collider.referenceList.GetAppliedItems(), (collision_reference,))
            self.assertIsNotNone(layer.GetPrimAtPath("/robot/empty"))
            self.assertEqual(clean_empty_visual_references(root / "robot.usd", urdf), 0)

    def test_missing_cache_is_not_created(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(clean_empty_visual_references(root / "robot.usd", root / "robot.urdf"), 0)
            self.assertEqual(list(root.iterdir()), [])
