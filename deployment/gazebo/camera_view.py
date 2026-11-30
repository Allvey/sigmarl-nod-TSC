"""Read-only camera/BEV/model-input rendering, without ROS or vehicle truth."""
import math
import cv2
import numpy as np

from camera_localization import CalibratedCamera
from policy_contract import footprint
from cpm_map import dashed_segments
from cpm_markings import physical_markings

BACKGROUND = (28, 24, 21)
TEXT = (235, 238, 240)
MUTED = (168, 166, 160)
COLORS = [(245, 205, 35), (155, 65, 245), (80, 220, 80), (245, 115, 185)]


def text(image, value, xy, color=TEXT, scale=.47):
    cv2.putText(image, value, tuple(map(int, xy)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def native_states(snapshot):
    """Match ExternalPolicy's world position/velocity unit conversion exactly."""
    result = {}
    scale, time_scale = snapshot["space_scale"], snapshot["time_scale"]
    origin = np.asarray(snapshot["model_origin"])
    for name, state in snapshot["states"].items():
        x, y, yaw, vx, vy, wz = state
        c, s = math.cos(yaw), math.sin(yaw)
        result[name] = [*(np.array([x, y])/scale+origin), yaw,
                        (c*vx-s*vy)*time_scale/scale, (s*vx+c*vy)*time_scale/scale, wz*time_scale]
    return result


class SceneView:
    def __init__(self, metadata, geometry, size=580):
        self.metadata, self.geometry, self.size = metadata, geometry, size
        self.bounds = geometry.get("crop_bounds", [-metadata["arena_size"][0]/2, metadata["arena_size"][0]/2,
                                                   -metadata["arena_size"][1]/2, metadata["arena_size"][1]/2])
        self.names = [c["name"] for c in metadata["cars"]]
        self.colors = {name: COLORS[i % len(COLORS)] for i, name in enumerate(self.names)}
        self.base = self.draw_map()
        self.remaps = {}

    def pixels(self, xy):
        p = np.asarray(xy, dtype=float).reshape(-1, 2)
        xmin, xmax, ymin, ymax = self.bounds
        return np.column_stack(((p[:, 0]-xmin)/(xmax-xmin)*(self.size-1),
                                (ymax-p[:, 1])/(ymax-ymin)*(self.size-1))).round().astype(np.int32)

    def line(self, image, points, color, width=1):
        if len(points) > 1:
            cv2.polylines(image, [self.pixels(points)], False, color, width, cv2.LINE_AA)

    def draw_map(self):
        image = np.full((self.size, self.size, 3), (45, 65, 48), np.uint8)
        for lane in self.geometry["lanelets"]:
            left, right = lane["left_boundary"], lane["right_boundary"]
            for i in range(len(left)-1):
                cv2.fillConvexPoly(image, self.pixels([left[i], right[i], right[i+1], left[i+1]]), (91, 88, 84))
        markings = self.metadata.get("physical_markings")
        if markings is None:
            markings = physical_markings(self.geometry, self.metadata["map"])
        width = max(1, round(self.metadata["map"]["marking_width"]/(self.bounds[1]-self.bounds[0])*self.size))
        for marking in markings:
            if marking["style"] == "solid":
                self.line(image, marking["points"], (204, 204, 204), width)
            elif marking["style"] == "dashed":
                options = self.metadata["map"]
                for a, b in dashed_segments(marking["points"], options["dash_length"], options["dash_gap"]):
                    self.line(image, [a, b], (80, 220, 245), width)
        for coordinate in np.arange(math.ceil(self.bounds[0]), self.bounds[1]+.001):
            x = self.pixels([[coordinate, 0]])[0, 0]
            cv2.line(image, (x, 0), (x, self.size-1), (71, 72, 69), 1)
            text(image, f"x={coordinate:g}", (x+3, self.size-8), scale=.35)
        for tag in self.metadata["ground_tags"]:
            p = tuple(self.pixels([[tag["x"], tag["y"]]])[0])
            cv2.rectangle(image, (p[0]-6, p[1]-6), (p[0]+6, p[1]+6), TEXT, 1)
            text(image, "T"+str(tag["id"]), (p[0]+8, p[1]+4), scale=.35)
        return image

    def remap(self, definition, matrix, distortion):
        key = (definition["name"], tuple(matrix), tuple(distortion))
        if key not in self.remaps:
            camera = CalibratedCamera(definition, matrix, distortion)
            xmin, xmax, ymin, ymax = self.bounds
            x, y = np.meshgrid(np.linspace(xmin, xmax, self.size), np.linspace(ymax, ymin, self.size))
            world = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
            projected = camera.project(world).reshape(self.size, self.size, 2).astype(np.float32)
            depth = ((world-camera.position) @ camera.rotation)[:, 2].reshape(x.shape)
            u, v = projected[:, :, 0], projected[:, :, 1]
            edge = np.minimum.reduce([u, v, definition["width"]-1-u, definition["height_pixels"]-1-v])
            valid = (edge >= 2) & (depth > 0)
            # Prefer the closer camera and feather its image boundaries.
            distance = np.linalg.norm(world-camera.position, axis=1).reshape(x.shape)
            weight = np.where(valid, np.minimum(edge/80, 1)/(distance*distance), 0).astype(np.float32)
            self.remaps[key] = (u, v, weight)
        return self.remaps[key]

    def birdseye(self, images, infos, definitions):
        total = np.zeros((self.size, self.size, 3), np.float32)
        weights = np.zeros((self.size, self.size), np.float32)
        for definition in definitions:
            name = definition["name"]
            if name not in images or name not in infos:
                continue
            matrix, distortion = infos[name]
            u, v, weight = self.remap(definition, matrix, distortion)
            warped = cv2.remap(images[name], u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            total += warped*weight[:, :, None]
            weights += weight
        output = np.full(total.shape, BACKGROUND, np.uint8)
        valid = weights > 0
        output[valid] = np.clip(total[valid]/weights[valid, None], 0, 255).astype(np.uint8)
        return output

    def schematic(self, snapshot, manifest, selected):
        image = self.base.copy()
        if not snapshot:
            text(image, "Waiting for an actual policy input snapshot", (20, 35))
            return image
        scale, origin = snapshot["space_scale"], np.array(snapshot["model_origin"])
        for name in self.names:
            color = self.colors[name]
            if manifest:
                self.line(image, manifest.get("reference_paths_world_m", {}).get(name, []), tuple(int(c*.65) for c in color), 1)
            if name not in snapshot["states"]:
                continue
            state = snapshot["states"][name]
            box = self.pixels(footprint(state, *snapshot["vehicle_size_m"]))
            cv2.fillConvexPoly(image, box, color)
            cv2.polylines(image, [box], True, TEXT if name == selected else BACKGROUND, 2, cv2.LINE_AA)
            x, y, yaw = state[:3]
            start, end = self.pixels([[x, y], [x+.27*math.cos(yaw), y+.27*math.sin(yaw)]])
            cv2.arrowedLine(image, tuple(start), tuple(end), (20, 25, 25), 2, cv2.LINE_AA, tipLength=.3)
            text(image, name, (start[0]+8, start[1]-9), TEXT, .42)
            points = (np.array(snapshot["reference_points_model"][name])-origin)*scale
            self.line(image, points, color, 2)
            for p in self.pixels(points):
                if 0 <= p[0] < self.size and 0 <= p[1] < self.size:
                    cv2.circle(image, tuple(p), 3, color, -1, cv2.LINE_AA)
        return image

    def dashboard(self, images, infos, definitions, snapshot=None, manifest=None, selected=None,
                  image_stamps=None, clock=None, active=False, reason=None):
        selected = selected or self.names[0]
        width = self.size
        height = max(self.size+370, 2*(self.size*3//4+43)+68)
        canvas = np.full((height, width*3, 3), BACKGROUND, np.uint8)
        for column, title in enumerate(("1  CAMERA INPUT", "2  GROUND-PLANE BIRD'S-EYE", "3  ACTUAL MODEL INPUT")):
            text(canvas, title, (column*width+16, 27), scale=.6)
        for index, definition in enumerate(definitions[:2]):
            name = definition["name"]
            top = 48+index*(width*3//4+43)
            image = images.get(name)
            text(canvas, name, (14, top), scale=.5)
            if image is not None:
                preview = cv2.resize(image, (width-16, (width-16)*3//4), interpolation=cv2.INTER_AREA)
                canvas[top+10:top+10+preview.shape[0], 8:width-8] = preview
            age = None if clock is None or not image_stamps or name not in image_stamps else clock-image_stamps[name]
            text(canvas, "waiting" if age is None else f"image t={image_stamps[name]:.3f}s | age={age:.3f}s",
                 (14, top+width*3//4+26), MUTED, .4)
        if len(definitions) == 1:
            top = 48+width*3//4+85
            text(canvas, "SINGLE CAMERA", (16, top), scale=.6)
            for i, line in enumerate(["Four corner Tags must fit in this image.",
                                      "Ground Tag IDs: "+", ".join(str(t["id"]) for t in self.metadata["ground_tags"]),
                                      "Camera height: %.2f m" % definitions[0]["height"],
                                      "Map crop: %.1f x %.1f m" % (self.bounds[1]-self.bounds[0], self.bounds[3]-self.bounds[2])]):
                text(canvas, line, (16, top+30+i*24), MUTED, .43)
        bev = self.birdseye(images, infos, definitions)
        canvas[48:48+width, width:width*2] = bev
        semantic = self.schematic(snapshot, manifest, selected)
        canvas[48:48+width, width*2:width*3] = semantic
        y = width+76
        for line in ["Warped CAMERA PIXELS on z=0 ground plane", "Known optical calibration; no vehicle truth",
                     "Road paint comes directly from the images.", "Raised vehicles/tags can ghost in this warp.",
                     "Correct roof-height vehicle poses are on the right.", "", "Right panel: KNOWN CPM map + measured states",
                     "Dots: exact short-term reference points used by Actor", "Boxes/arrows: actual input footprint and heading",
                     "Keys 1-4: select car / its 32 observation values", "Q / Esc: close this read-only display"]:
            text(canvas, line, (width+15, y), MUTED, .41)
            y += 22
        y = width+74
        if snapshot:
            age = None if clock is None else clock-snapshot["stamp"]
            label = "LIVE POLICY" if active else "LAST INPUT (policy stopped)"
            text(canvas, f"{label} | source={snapshot['state_source']}", (width*2+12, y),
                 (90, 230, 120) if active else (100, 200, 250), .45)
            text(canvas, f"seq={snapshot['seq']} t={snapshot['stamp']:.3f}s age={age:.3f}s" if age is not None else f"seq={snapshot['seq']}",
                 (width*2+12, y+22), MUTED, .42)
            native = native_states(snapshot)
            for i, name in enumerate(self.names):
                st, model = snapshot["states"][name], native[name]
                text(canvas, f"{name}: map=({st[0]:+.2f},{st[1]:+.2f}) yaw={math.degrees(st[2]):+.1f}deg", (width*2+12, y+48+i*18), self.colors[name], .4)
            st = native[selected]
            text(canvas, f"{selected} native: x={st[0]:.3f} y={st[1]:.3f} vx={st[3]:+.3f} vy={st[4]:+.3f}", (width*2+12, y+130), scale=.4)
            text(canvas, f"Exact Actor observation [{selected}, 32] (normalized)", (width*2+12, y+155), self.colors[selected], .43)
            observation = snapshot["observations"][selected]
            for j, value in enumerate(observation):
                col, row = j % 8, j // 8
                x0, y0 = width*2+10+col*(width-20)//8, y+172+row*29
                cv2.rectangle(canvas, (x0, y0-14), (x0+(width-24)//8-3, y0+10), (55, 43, 36), -1)
                text(canvas, f"{j}:{value:+.2f}", (x0+2, y0+1), TEXT, .31)
        else:
            text(canvas, "Run: launch_jetauto.sh policy --duration 5", (width*2+12, y), MUTED, .42)
        if reason:
            text(canvas, str(reason)[:80], (width*2+12, height-12), (100, 150, 250), .38)
        return canvas
