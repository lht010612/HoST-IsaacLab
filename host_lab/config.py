"""Effective legacy configuration and robot description, without simulator imports."""

import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "legged_gym/resources/robots/g1/g1_23dof.urdf"


class Config(dict):
    """Configuration supporting both attribute and dictionary access."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


def config_tree(value):
    if isinstance(value, dict):
        return Config({k: config_tree(v) for k, v in value.items()})
    if isinstance(value, list):
        return [config_tree(v) for v in value]
    return value


def load_config(task_name):
    variant = task_name.removeprefix("g1_")
    data = json.loads((Path(__file__).parent / "legacy/configs.json").read_text())
    if variant not in data:
        raise ValueError("Unknown HoST task: " + task_name)
    return config_tree(data[variant]["env"]), config_tree(data[variant]["train"])


def robot_description():
    """Resolve the URDF tree in depth-first order, as used by the original policy."""
    root = ET.parse(URDF).getroot()
    joints = root.findall("joint")
    children = {}
    child_links = set()
    for joint in joints:
        children.setdefault(joint.find("parent").attrib["link"], []).append(joint)
        child_links.add(joint.find("child").attrib["link"])
    base = next(n.attrib["name"] for n in root.findall("link") if n.attrib["name"] not in child_links)
    names, bodies, limits = [], [], []

    def visit(link):
        bodies.append(link)
        for joint in children.get(link, []):
            if joint.attrib["type"] not in ("fixed", "floating"):
                names.append(joint.attrib["name"])
                limit = joint.find("limit")
                limits.append([float(limit.attrib[key]) for key in ("lower", "upper", "velocity", "effort")])
            visit(joint.find("child").attrib["link"])

    visit(base)
    return names, bodies, limits


def xyzw_to_wxyz(q):
    norm = math.sqrt(sum(v * v for v in q))
    if norm == 0:
        raise ValueError("Initial quaternion has zero length")
    return tuple(q[i] / norm for i in (3, 0, 1, 2))
