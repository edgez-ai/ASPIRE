"""Length calibration for the pinned R1-7A model. XML input remains untouched."""
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


LINKS = ["base_link", *(f"Link{i}" for i in range(1, 8)), "dex1_base_link"]


def positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def multiply(element, attribute, factor):
    if attribute in element.attrib:
        values = [float(v) * factor for v in element.get(attribute).split()]
        element.set(attribute, " ".join(format(v, ".16g") for v in values))


def resize_body(xml, body, scale):
    if math.isclose(scale, 1, abs_tol=1e-10, rel_tol=0):
        return
    # The pinned model uses distinct, body-local meshes and explicit full inertias.
    for geom in body.findall("geom"):
        mesh = xml.find(f"asset/mesh[@name='{geom.attrib['mesh']}']")
        mesh.set("scale", " ".join([format(scale, ".16g")]*3))
        multiply(geom, "pos", scale)
    for child in list(body):
        if child.tag in ("body", "joint", "site", "inertial"):
            multiply(child, "pos", scale)
    inertia = body.find("inertial")
    multiply(inertia, "mass", scale**3)
    multiply(inertia, "fullinertia", scale**5)


def validate_dimensions(config):
    if not isinstance(config, dict) or set(config) != {"segment_lengths_mm", "dex1_scale", "tcp_offset_mm"}:
        raise ValueError("Expected complete R1 lengths, gripper scale and TCP calibration")
    lengths = config["segment_lengths_mm"]
    if not isinstance(lengths, dict) or set(lengths) != set(LINKS[:-1]):
        raise ValueError("Expected all eight named R1 segment lengths")
    for name, length in lengths.items():
        positive(length, name)
    positive(config["dex1_scale"], "dex1_scale")
    tcp = config["tcp_offset_mm"]
    if not isinstance(tcp, list) or len(tcp) != 3 or any(
        type(v) not in (int, float) or not math.isfinite(v) for v in tcp
    ):
        raise ValueError("tcp_offset_mm must be three finite numbers")
    return config


def load_dimensions(path=None):
    """Expand optional local overrides against the shipped simulator calibration."""
    config = json.loads(Path(__file__).with_name("r1_dimensions.json").read_text())
    if path is not None:
        overrides = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(overrides, dict) or overrides.keys() - config.keys():
            raise ValueError("Invalid R1 dimension overrides")
        lengths = overrides.pop("segment_lengths_mm", {})
        if not isinstance(lengths, dict):
            raise ValueError("Expected named R1 segment lengths")
        config["segment_lengths_mm"].update(lengths)
        if "dex1_scale" in overrides and "tcp_offset_mm" not in overrides:
            scale = positive(overrides["dex1_scale"], "dex1_scale") / config["dex1_scale"]
            config["tcp_offset_mm"] = [v * scale for v in config["tcp_offset_mm"]]
        config.update(overrides)
    return validate_dimensions(config)


def apply_dimensions(xml, dimensions):
    config = validate_dimensions(dimensions) if isinstance(dimensions, dict) else load_dimensions(dimensions)
    lengths = config["segment_lengths_mm"]
    for parent, child in zip(LINKS, LINKS[1:]):
        if parent not in lengths:
            continue
        body = xml.find(f".//body[@name='{parent}']")
        offset = np.fromstring(body.find(f"body[@name='{child}']").attrib["pos"], sep=" ")
        scale = positive(lengths[parent], parent) / (1000 * np.linalg.norm(offset))
        resize_body(xml, body, scale)

    scale = positive(config.get("dex1_scale", 1), "dex1_scale")
    palm = xml.find(".//body[@name='dex1_base_link']")
    for body in palm.iter("body"):
        resize_body(xml, body, scale)
        for joint in body.findall("joint[@type='slide']"):
            multiply(joint, "range", scale)
    tcp = config["tcp_offset_mm"]
    ET.SubElement(palm, "site", name="grasp_tcp", pos=" ".join(str(v/1000) for v in tcp),
                  size=".001", rgba="0 0 0 0")
