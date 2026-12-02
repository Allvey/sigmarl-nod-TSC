"""Offline pavement union builder (Shapely needed only to rebuild assets).

Run with the project's Python: python -m scripts.build_physical_road_assets
Map parsers supply the exact simulation-world geometry. Runtime only reads JSON.
"""
import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def build(scenario):
    import numpy as np
    from shapely.geometry import Polygon, Point
    from shapely.ops import unary_union
    from utilities.constants import SCENARIOS
    from utilities.map_manager import MapManager

    layout = SCENARIOS[scenario]
    parser = MapManager(scenario_type=scenario, device='cpu').parser
    caps, polygons = [], []
    source = ROOT / layout['map_path']
    asset_path = layout.get('geometry_asset_path')
    if asset_path:
        asset = json.loads((ROOT / asset_path).read_text())
        polygons = [Polygon(r[0], r[1:]) for r in asset['collision_regions']]
    else:
        for lane in parser.lanelets_all:
            left = lane['left_boundary'].cpu().numpy()
            right = lane['right_boundary'].cpu().numpy()
            poly = Polygon(np.concatenate((left, right[::-1])))
            polygons.append(poly if poly.is_valid else poly.buffer(0))
            center = lane['center_line'].cpu().numpy()
            for idx, other in ((0, 1), (-1, -2)):
                tangent = center[idx]-center[other]
                tangent /= max(np.linalg.norm(tangent), 1e-12)
                caps.append((left[idx], right[idx], tangent))
    pavement = unary_union(polygons).buffer(1e-5, join_style=2).buffer(-1e-5, join_style=2)
    portals = []
    for left, right, tangent in caps:
        midpoint = (left+right)/2
        if (all(pavement.boundary.distance(Point(p)) < 3e-5 for p in (left, right, midpoint))
                and not pavement.covers(Point(midpoint+.001*tangent))):
            extension = .3*tangent
            portals.append(Polygon([left, right, right+extension, left+extension]))
    pavement = unary_union([pavement] + portals).simplify(.0002, preserve_topology=True)
    pieces = list(pavement.geoms) if pavement.geom_type == 'MultiPolygon' else [pavement]
    if any(p.geom_type != 'Polygon' or not p.is_valid for p in pieces):
        raise ValueError(f'Invalid physical road union: {scenario}')
    regions = [[list(p.exterior.coords)[:-1]] + [list(h.coords)[:-1] for h in p.interiors]
               for p in pieces]
    data = dict(version=1, coordinates='simulation_world', source=layout['map_path'],
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                source_geometry_asset=asset_path, union_tolerance_m=1e-5,
                simplify_tolerance_m=.0002, terminal_extension_m=.3,
                portal_count=len(portals), collision_regions=regions)
    path = ROOT/'assets/maps/physical'/(source.stem+'.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(',', ':'))+'\n')
    print(f'{scenario}: {len(pieces)} regions, {sum(len(r) for r in regions)} rings -> {path.relative_to(ROOT)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenarios', nargs='+', default=[
        'CPM_mixed', 'intersection_1', 'intersection_2', 'intersection_3',
        'on_ramp_1', 'roundabout_1', 'roundabout_realistic', 'bottleneck_1'])
    for scenario in parser.parse_args().scenarios:
        build(scenario)


if __name__ == '__main__':
    main()
