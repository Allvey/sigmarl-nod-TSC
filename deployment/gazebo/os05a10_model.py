"""Dimensioned OS05A10 USB camera visual approximation; not manufacturer CAD.

Local +X is the viewing direction, and the aperture is at the model origin.
Overall envelope: X=[-22.1,0], Y/Z=[-12.5,12.5] millimetres.
Source: https://www.waveshare.com/wiki/OS05A10_5MP_USB_Camera_(A)
"""
import copy
import math
from pathlib import Path
import xml.etree.ElementTree as ET
from xml.dom import minidom

ROOT = Path(__file__).resolve().parent


def element(parent, tag, value=None, **attributes):
    node = ET.SubElement(parent, tag, attributes)
    if value is not None:
        node.text = str(value)
    return node


def visual(link, name, kind, dimensions, position, color):
    node = element(link, "visual", name=name)
    pose = list(position) + ([0, math.pi / 2, 0] if kind == "cylinder" else [0, 0, 0])
    element(node, "pose", " ".join(map(str, pose)))
    geometry = element(element(node, "geometry"), kind)
    if kind == "box":
        element(geometry, "size", " ".join(map(str, dimensions)))
    else:
        element(geometry, "radius", dimensions[0])
        element(geometry, "length", dimensions[1])
    material = element(node, "material")
    for key in ("ambient", "diffuse"):
        element(material, key, " ".join(map(str, color)))
    element(node, "cast_shadows", "false")
    return node


def model():
    m = ET.Element("model", name="OS05A10_5MP_USB_Camera_A")
    element(m, "static", "true")
    link = element(m, "link", name="camera_body")
    green, dark, silver, gold = (0.04, .32, .13, 1), (.035, .035, .04, 1), (.65, .67, .7, 1), (.7, .53, .18, 1)
    visual(link, "pcb_25mm", "box", (.0016, .025, .025), (-.017, 0, 0), green)
    visual(link, "lens_holder", "box", (.005, .016, .016), (-.0135, 0, 0), dark)
    visual(link, "lens_barrel_14mm", "cylinder", (.007, .012), (-.006, 0, 0), dark)
    visual(link, "lens_front_rim", "cylinder", (.0065, .0005), (-.00025, 0, 0), (.13, .13, .14, 1))
    visual(link, "lens_glass", "cylinder", (.0046, .0001), (-.00008, 0, 0), (.035, .09, .16, 1))
    visual(link, "rear_processor", "box", (.002, .01, .009), (-.019, 0, 0), dark)
    visual(link, "usb_type_c_shell", "box", (.0043, .009, .0034), (-.01995, 0, .008), silver)
    visual(link, "usb_type_c_opening", "box", (.0001, .007, .0018), (-.02205, 0, .008), dark)
    visual(link, "sh1_0_4pin_socket", "box", (.003, .007, .004), (-.0193, 0, -.008), (.85, .83, .75, 1))
    for i in range(4):
        visual(link, "connector_contact_" + str(i), "box", (.0002, .0004, .0014),
               (-.02085, (i - 1.5) * .001, -.008), gold)
    for y in (-.0105, .0105):
        for z in (-.0105, .0105):
            suffix = str(y) + "_" + str(z)
            visual(link, "mounting_pad_" + suffix, "cylinder", (.0018, .0001), (-.01615, y, z), gold)
            visual(link, "mounting_hole_" + suffix, "cylinder", (.001, .00012), (-.01608, y, z), dark)
    return m


def add_visuals(link):
    for item in model().findall("link/visual"):
        link.append(copy.deepcopy(item))


if __name__ == "__main__":
    destination = ROOT / "models/os05a10_usb_camera_a"
    destination.mkdir(parents=True, exist_ok=True)
    sdf = ET.Element("sdf", version="1.6")
    sdf.append(model())
    (destination / "model.sdf").write_bytes(minidom.parseString(ET.tostring(sdf)).toprettyxml(indent="  ", encoding="utf-8"))
