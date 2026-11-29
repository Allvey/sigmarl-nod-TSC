#!/usr/bin/python3
"""Extract current SDF collision shapes and compare them to policy guard footprints."""
import argparse
import json
import math
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch, Polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from jetauto_model import transform
from policy_contract import footprint

ROOT = Path(__file__).resolve().parent
COLORS = {"box": "#56a675", "cylinder": "#44546a", "mesh": "#c99342"}


def pose(element):
    if element is None:
        return np.eye(4)
    if element.get("relative_to"):
        raise ValueError("Explicit SDF relative_to frames need resolution")
    values = list(map(float, element.text.split()))
    return transform(values[:3], values[3:])


def geometry_faces(geometry):
    if geometry.find("box") is not None:
        size = np.fromstring(geometry.findtext("box/size"), sep=" ") / 2
        points = np.array([[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
                           [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]]) * size
        return "box", [points[list(indices)] for indices in
                       ((0,1,2,3), (4,5,6,7), (0,1,5,4), (1,2,6,5), (2,3,7,6), (3,0,4,7))]
    if geometry.find("cylinder") is not None:
        radius = float(geometry.findtext("cylinder/radius"))
        half = float(geometry.findtext("cylinder/length")) / 2
        angles = np.linspace(0, 2 * math.pi, 65)[:-1]
        ring = np.column_stack((radius * np.cos(angles), radius * np.sin(angles), np.zeros(64)))
        lower, upper = ring + [0,0,-half], ring + [0,0,half]
        return "cylinder", [lower, upper] + [np.array([lower[i], lower[(i+1)%64], upper[(i+1)%64], upper[i]]) for i in range(64)]
    if geometry.find("mesh") is not None:
        uri = geometry.findtext("mesh/uri")
        path = Path((uri[7:] if uri.startswith("file://") else uri).replace("/workspace/", str(ROOT) + "/"))
        data = path.read_bytes()
        count = struct.unpack_from("<I", data, 80)[0]
        if len(data) != 84 + count * 50:
            raise ValueError("Only binary STL collision meshes supported: " + str(path))
        scale = np.fromstring(geometry.findtext("mesh/scale", "1 1 1"), sep=" ")
        faces = [np.array(struct.unpack_from("<12fH", data, 84 + i * 50)[3:12]).reshape(3,3) * scale for i in range(count)]
        return "mesh", faces
    raise ValueError("Unsupported collision geometry")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--car", default="car_0")
    parser.add_argument("--output", type=Path, default=ROOT / "runtime/ros2/collision_geometry")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((ROOT / "generated/ros2/arena_metadata.json").read_text())
    model = ET.parse(ROOT / "generated/ros2/arena.world").find(f".//model[@name='{args.car}']")
    if model is None:
        raise ValueError("Unknown vehicle: " + args.car)
    shapes, bounds = [], []
    for link in model.findall("link"):
        for collision in link.findall("collision"):
            kind, faces = geometry_faces(collision.find("geometry"))
            matrix = pose(link.find("pose")) @ pose(collision.find("pose"))
            faces = [points @ matrix[:3,:3].T + matrix[:3,3] for points in faces]
            points = np.concatenate(faces)
            bounds.append({"name": collision.get("name"), "kind": kind,
                           "min_m": points.min(0).tolist(), "max_m": points.max(0).tolist()})
            shapes.append((kind, faces))
    all_points = np.concatenate([np.concatenate(faces) for _, faces in shapes])
    minimum, maximum = all_points.min(0), all_points.max(0)
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        plt.rcParams["font.family"] = FontProperties(fname=str(font)).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    figure = plt.figure(figsize=(15, 8))
    figure.subplots_adjust(left=0.06, right=0.97, bottom=0.19, top=0.86, wspace=0.12)
    top = figure.add_subplot(1, 2, 1)
    spatial = figure.add_subplot(1, 2, 2, projection="3d")
    for kind, faces in shapes:
        top.add_collection(PolyCollection([p[:,:2] * 100 for p in faces], facecolor=COLORS[kind], edgecolor="none", alpha=1))
        spatial.add_collection3d(Poly3DCollection([p * 100 for p in faces], facecolor=COLORS[kind], edgecolor=COLORS[kind], linewidth=0.15, alpha=0.65))
    length, width = metadata["vehicle"]["length"], metadata["vehicle"]["width"]
    for padding, color, style in ((0, "#e03131", "-"), (0.01, "#845ef7", "--")):
        corners = np.array(footprint([0,0,0], length, width, padding)) * 100
        top.add_patch(Polygon(corners, closed=True, fill=False, edgecolor=color, linestyle=style, linewidth=2))
        loop = np.vstack((corners, corners[0]))
        spatial.plot(loop[:,0], loop[:,1], np.zeros(len(loop)), color=color, linestyle=style, linewidth=2)
    top.scatter(0,0, color="black", marker="+", s=100, zorder=10)
    top.annotate("base_footprint", (0,0), xytext=(-7,-2), fontsize=10)
    top.annotate("车头 +X", xy=(18,0), xytext=(11,0), arrowprops={"arrowstyle":"->"}, ha="right", va="center")
    top.annotate("车左 +Y", xy=(0,17), xytext=(0,14.8), arrowprops={"arrowstyle":"->"}, ha="center")
    top.annotate("", xy=(-length*50,-17), xytext=(length*50,-17), arrowprops={"arrowstyle":"<->", "color":"#e03131"})
    top.text(0,-18,"越界检查长度 30.2 cm", ha="center", color="#c92a2a")
    top.annotate("", xy=(-18,-width*50), xytext=(-18,width*50), arrowprops={"arrowstyle":"<->", "color":"#e03131"})
    top.text(-19,0,"越界检查宽度 26.0 cm", ha="center", va="center", rotation=90, color="#c92a2a")
    top.set(xlim=(-21,21), ylim=(-20,20), aspect="equal", xlabel="X / cm", ylabel="Y / cm", title="俯视：真实物理碰撞几何与策略检查矩形")
    top.grid(alpha=0.15)
    handles = [Patch(color=COLORS[k], label=n) for k,n in (("box","底盘盒体：29.7 × 14.5 cm"), ("cylinder","四个车轮：圆柱碰撞体"), ("mesh","后侧屏幕：STL 碰撞网格"))]
    handles += [plt.Line2D([],[], color="#e03131", lw=2, label="越界检查：30.2 × 26.0 cm"),
                plt.Line2D([],[], color="#845ef7", lw=2, ls="--", label="车车接触预警：32.2 × 28.0 cm")]
    figure.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5,0.025), frameon=False, fontsize=10)
    spatial.set(xlim=(-18,18), ylim=(-16,16), zlim=(0,27), xlabel="X / cm", ylabel="Y / cm", zlabel="Z / cm", title="三维：从当前 arena.world 提取的 6 个碰撞体")
    if hasattr(spatial, "set_box_aspect"):
        spatial.set_box_aspect((36,32,27))
    spatial.view_init(elev=24, azim=-55)
    figure.suptitle("当前 JetAuto 碰撞轮廓（车体坐标；三台车使用同一几何）", fontsize=16)
    if font.exists():
        for artist in figure.findobj(matplotlib.text.Text):
            artist.set_fontproperties(FontProperties(fname=str(font), size=artist.get_fontsize()))
    figure.savefig(args.output / "collision_geometry.png", dpi=160, bbox_inches="tight")
    figure.savefig(args.output / "collision_geometry.svg", bbox_inches="tight")
    report = {"source": str(ROOT / "generated/ros2/arena.world"), "car": args.car,
              "frame": "base_footprint", "collision_count": len(shapes), "collision_bounds_min_m": minimum.tolist(),
              "collision_bounds_max_m": maximum.tolist(), "collision_total_size_m": (maximum-minimum).tolist(),
              "road_guard_rectangle_m": [length, width], "contact_guard_rectangle_m": [length+.02, width+.02],
              "collisions": bounds}
    (args.output / "collision_geometry.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k:v for k,v in report.items() if k != "collisions"}, indent=2))


if __name__ == "__main__":
    main()
