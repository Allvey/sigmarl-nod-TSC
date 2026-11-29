#!/usr/bin/python3
"""Compare training/JetAuto footprints, optionally display visual references in Gazebo."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import runpy
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "runtime/ros2/vehicle_size_comparison"
MODEL = "vehicle_size_comparison"


def dimensions():
    # Load the constants file without utilities/__init__.py, which imports Torch.
    AGENTS = runpy.run_path(str(ROOT.parents[1] / "utilities/constants.py"))["AGENTS"]
    meta = json.loads((ROOT / "generated/ros2/arena_metadata.json").read_text())
    manifest = json.loads((ROOT / "runtime/ros2/policy_manifest.json").read_text())
    scale = manifest["space_scale"]
    native = [AGENTS["length"], AGENTS["width"]]
    scaled = [v * scale for v in native]
    jetauto = [meta["vehicle"]["length"], meta["vehicle"]["width"]]
    return {"space_scale": scale, "training_model_m": native, "training_scaled_m": scaled,
            "jetauto_guard_m": jetauto, "current_policy_footprint_model_m": [v / scale for v in jetauto],
            "lane_width_gazebo_m": meta["lane_width"],
            "length_change_percent": (jetauto[0] / scaled[0] - 1) * 100,
            "width_change_percent": (jetauto[1] / scaled[1] - 1) * 100,
            "side_clearance_m": {"training_scaled": (meta["lane_width"] - scaled[1]) / 2,
                                  "jetauto": (meta["lane_width"] - jetauto[1]) / 2}}


def box(link, name, size, xyz, color):
    visual = ET.SubElement(link, "visual", name=name)
    ET.SubElement(visual, "pose").text = " ".join(map(str, [*xyz, 0, 0, 0]))
    geometry = ET.SubElement(visual, "geometry")
    ET.SubElement(ET.SubElement(geometry, "box"), "size").text = " ".join(map(str, size))
    material = ET.SubElement(visual, "material")
    for key in ("ambient", "diffuse"):
        ET.SubElement(material, key).text = " ".join(map(str, [*color, 1]))
    ET.SubElement(visual, "cast_shadows").text = "false"


def make_display(data):
    """Only visuals, no collision/sensor/plugin/ROS interfaces; outside the road."""
    sdf = ET.Element("sdf", version="1.6")
    model = ET.SubElement(sdf, "model", name=MODEL)
    ET.SubElement(model, "static").text = "true"
    ET.SubElement(model, "pose").text = "1.65 1.65 0 0 0 0"
    link = ET.SubElement(model, "link", name="display")
    box(link, "background", [.95, 1.55, .001], [0,0,.001], [.85,.88,.9])
    for index, (row, color) in enumerate(((.5, [.16,.39,.85]), (0, [.16,.65,.3]), (-.5, [.94,.56,.1]))):
        # One, two, three short marks identify rows in the top-down view.
        for mark in range(index + 1):
            box(link, "row_%d_mark_%d" % (index, mark), [.025,.06,.003],
                [-.4 + mark*.04, row,.004], color)
    for key, row, color in (("training_scaled_m", .5, [.16,.39,.85]),
                            ("training_model_m", -.5, [.94,.56,.1])):
        # VMAS is planar: thickness is only for rendering, not a physical height.
        box(link, key, [*data[key], .008], [0,row,.008], color)
    source = ET.parse(ROOT / "generated/ros2/arena.world").find(".//model[@name='car_0']/link[@name='base_footprint']")
    for visual in source.findall("visual"):
        replica = copy.deepcopy(visual)
        replica.set("name", "reference_" + replica.get("name"))
        link.append(replica)
    # Red outline: same length/width used in policy road-exit checks.
    length, width = data["jetauto_guard_m"]
    for sign in (-1, 1):
        box(link, "jetauto_length_%d" % sign, [length,.005,.003], [0,sign*width/2,.004], [.9,.1,.1])
        box(link, "jetauto_width_%d" % sign, [.005,width,.003], [sign*length/2,0,.004], [.9,.1,.1])
    ET.ElementTree(sdf).write(OUTPUT / "comparison.sdf", encoding="unicode")


def plot(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Rectangle
    import numpy as np
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(13,6))
    fig.subplots_adjust(left=.07,right=.97,bottom=.2,top=.85,wspace=.3)
    colors = ("#2b6bce", "#299b54", "#dd8b14")
    labels = ("训练车 ×3：48×24 cm", "JetAuto：30.2×26 cm", "训练原尺寸：16×8 cm")
    for key, color, label in zip(("training_scaled_m", "jetauto_guard_m", "training_model_m"), colors, labels):
        length, width = np.array(data[key]) * 100
        axes[0].add_patch(Rectangle((-length/2,-width/2), length,width, fill=False, edgecolor=color, linewidth=2.5, label=label))
    axes[0].scatter(0,0,marker="+",color="black")
    axes[0].annotate("车头 +X", (27,0), (17,0), arrowprops={"arrowstyle":"->"}, va="center")
    axes[0].set(xlim=(-28,29),ylim=(-18,18),aspect="equal", xlabel="长度方向 / cm",ylabel="宽度方向 / cm", title="同一中心、同一物理尺度的俯视轮廓")
    axes[0].grid(alpha=.2)
    lane = data["lane_width_gazebo_m"] * 100
    for x, key, color in ((0, "training_scaled_m", colors[0]), (65,"jetauto_guard_m",colors[1])):
        length,width=np.array(data[key])*100
        axes[1].add_patch(Rectangle((x-28,-lane/2),56,lane,facecolor="#eeeeee",edgecolor="none"))
        for y in (-lane/2,lane/2):
            axes[1].plot([x-28,x+28],[y,y], color="#555555",lw=1.3)
        axes[1].add_patch(Rectangle((x-length/2,-width/2),length,width,facecolor=color,alpha=.8))
        margin=(lane-width)/2
        axes[1].annotate("",(x,lane/2),(x,width/2),arrowprops={"arrowstyle":"<->"})
        axes[1].text(x+2,(lane/2+width/2)/2,"%.1f cm" % margin,va="center",fontsize=10)
        axes[1].text(x,-29,"训练车 ×3" if x==0 else "JetAuto",ha="center")
    axes[1].set(xlim=(-30,95),ylim=(-35,34),aspect="equal",title="在当前 45 cm 单车道中居中放置")
    axes[1].axis("off")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles,names,loc="lower center",ncol=3,bbox_to_anchor=(.5,.07),frameon=False)
    fig.suptitle("JetAuto 与原 VMAS 训练车辆：地图放大 3 倍，车体并非等比例",fontsize=15)
    fig.text(.5,.025,"Gazebo 展示板位于东北角：从上到下为蓝色训练车×3、JetAuto、橙色训练车原尺寸。",ha="center",fontsize=10)
    if font.exists():
        for text in fig.findobj(matplotlib.text.Text):
            text.set_fontproperties(FontProperties(fname=str(font),size=text.get_fontsize()))
    fig.savefig(OUTPUT / "size_comparison.png",dpi=160,bbox_inches="tight")
    fig.savefig(OUTPUT / "size_comparison.svg",bbox_inches="tight")


def apply_display(remove=False):
    import rclpy
    from gazebo_msgs.srv import SpawnEntity, DeleteEntity
    rclpy.init()
    node = rclpy.create_node("vehicle_size_display")
    def call(kind, service, request):
        client = node.create_client(kind,service)
        if not client.wait_for_service(timeout_sec=10):
            raise RuntimeError("Gazebo service unavailable: " + service)
        future = client.call_async(request)
        rclpy.spin_until_future_complete(node,future,timeout_sec=10)
        if not future.done():
            raise RuntimeError("Gazebo service timed out: " + service)
        return future.result()
    try:
        request=DeleteEntity.Request();request.name=MODEL
        call(DeleteEntity,"/delete_entity",request)
        if not remove:
            request=SpawnEntity.Request();request.name=MODEL
            request.xml=(OUTPUT/"comparison.sdf").read_text()
            request.initial_pose.orientation.w=1.
            response=call(SpawnEntity,"/spawn_entity",request)
            if not response.success:
                raise RuntimeError(response.status_message)
            print(response.status_message)
        else:
            print("Size comparison display removed")
    finally:
        node.destroy_node();rclpy.shutdown()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spawn",action="store_true",help="Add a visual-only comparison stand to the running Gazebo")
    parser.add_argument("--remove",action="store_true",help="Remove only the comparison stand")
    parser.add_argument("--apply-sdf",action="store_true",help=argparse.SUPPRESS)
    parser.add_argument("--delete-model",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.apply_sdf or args.delete_model:
        apply_display(args.delete_model);return
    if not args.remove:
        OUTPUT.mkdir(parents=True,exist_ok=True)
        data=dimensions()
        (OUTPUT/"dimensions.json").write_text(json.dumps(data,indent=2)+"\n")
        make_display(data);plot(data)
        print(json.dumps(data,indent=2))
    if args.spawn or args.remove:
        command="source /opt/ros/humble/setup.bash; exec /usr/bin/python3 /workspace/compare_vehicle_sizes.py "
        command += "--delete-model" if args.remove else "--apply-sdf"
        subprocess.run(["docker","exec","sigmarl-jetauto-humble","/bin/bash","-lc",command],check=True)


if __name__=="__main__":
    main()
