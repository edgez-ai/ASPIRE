"""Length calibration for the pinned R1-7A model. XML input remains untouched."""
import json
import math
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


def apply_dimensions(xml, path):
    config = json.loads(path.read_text(encoding="utf-8-sig")) if path else {}
    unknown = config.keys() - {"segment_lengths_mm", "dex1_scale", "tcp_offset_mm"}
    if unknown:
        raise ValueError(f"Unknown dimension fields: {sorted(unknown)}")
    lengths = config.get("segment_lengths_mm", {})
    if not isinstance(lengths, dict) or set(lengths) - set(LINKS[:-1]):
        raise ValueError(f"Expected segment names from {LINKS[:-1]}")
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
    # Omitted TCP follows the resized tool; an explicit value is an absolute calibration.
    tcp = config.get("tcp_offset_mm", [131 * scale, 0, 0])
    if not isinstance(tcp, list) or len(tcp) != 3 or any(
        type(v) not in (int,float) or not math.isfinite(v) for v in tcp
    ):
        raise ValueError("tcp_offset_mm must be three finite numbers")
    ET.SubElement(palm, "site", name="grasp_tcp", pos=" ".join(str(v/1000) for v in tcp),
                  size=".001", rgba="0 0 0 0")
