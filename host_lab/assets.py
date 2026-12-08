"""Repair empty visual references produced by the Isaac Sim 5.1 URDF importer."""

from dataclasses import fields
from pathlib import Path
import xml.etree.ElementTree as ET


def clean_empty_visual_references(usd_path, urdf_path):
    """Remove dangling internal visual references only for URDF links without visuals.

    Empty visual prims can remain in the USD. Bodies, joints, collision shapes,
    and references belonging to links with actual visual geometry are preserved.
    Only the generated asset cache is edited; the original URDF is read-only.
    """
    from pxr import Sdf

    usd_path = Path(usd_path)
    base_path = usd_path.parent / "configuration" / (usd_path.stem + "_base.usd")
    if not base_path.is_file():
        return 0
    empty_links = {link.attrib["name"] for link in ET.parse(urdf_path).getroot().findall("link")
                   if not link.findall("visual")}
    layer = Sdf.Layer.FindOrOpen(str(base_path))
    if layer is None:
        raise RuntimeError("Could not open generated USD layer: " + str(base_path))
    dangling = []

    def inspect(path):
        spec = layer.GetPrimAtPath(path)
        if (spec is None or spec.name != "visuals" or spec.nameParent is None
                or spec.nameParent.name not in empty_links):
            return
        for reference in spec.referenceList.GetAppliedItems():
            if (not reference.assetPath and str(reference.primPath).startswith("/visuals/")
                    and not layer.GetPrimAtPath(reference.primPath)):
                dangling.append((spec, reference))

    layer.Traverse(Sdf.Path.absoluteRootPath, inspect)
    if dangling:
        with Sdf.ChangeBlock():
            for spec, reference in dangling:
                spec.referenceList.Remove(reference)
        layer.Save()
    return len(dangling)


def spawn_host_urdf(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Convert, repair, then use Isaac Lab's public USD spawner and cloning logic."""
    from isaaclab.sim.converters import UrdfConverter
    from isaaclab.sim.spawners.from_files import spawn_from_urdf
    from isaaclab.sim.spawners.from_files.from_files_cfg import FileCfg, UsdFileCfg

    # The spawner callback does not change the converted asset. Keep the original
    # converter cache key so adding this repair does not force a fresh import.
    converter_cfg = cfg.copy()
    converter_cfg.func = spawn_from_urdf
    converter = UrdfConverter(converter_cfg)
    removed = clean_empty_visual_references(converter.usd_path, cfg.asset_path)
    if removed:
        print(f"[HoST] Repaired {removed} empty visual references in the generated G1 asset cache.", flush=True)
    common = {field.name: getattr(cfg, field.name) for field in fields(FileCfg) if field.name != "func"}
    usd_cfg = UsdFileCfg(usd_path=converter.usd_path, **common)
    return usd_cfg.func(prim_path, usd_cfg, translation=translation, orientation=orientation, **kwargs)
