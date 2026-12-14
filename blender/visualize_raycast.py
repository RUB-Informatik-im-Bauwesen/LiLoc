"""Blender visualization of LiLoc raycast results.

Loads `raycast_results.json` (written by demo.py) and builds a scene with:
  * scanner models at their poses
  * the raycasts (origin -> hit, or origin -> origin+dir for misses)
  * the matched phone images, pasted at their 3D hit locations (or at max range
    on a miss) facing the camera

Run from the Scripting workspace (F3 -> "Run Script"), or headless:
    blender --python blender/visualize_raycast.py -- /path/to/raycast_results.json
"""

import json
import os
import sys

import bpy
from mathutils import Vector, Matrix

# ------------------------------- Config -------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_HERE)

argv = sys.argv
_args = argv[argv.index("--") + 1:] if "--" in argv else []
JSON_PATH = _args[0] if _args else os.path.join(
    REPO_ROOT, "data", "rub_parkhaus", "out", "raycast_results.json")

SCAN_MODEL = os.path.join(REPO_ROOT, "example", "rtc_360_model.obj")
SCAN_MODEL_SCALE = 1.5

IMAGE_WIDTH = 1.0      # world-space width (m) of each pasted phone image
RAY_RADIUS = 0.02
MISS_LENGTH = 20.0     # how far a miss ray is drawn (m); match the raycast tube length
ORIGIN_MARKER_RADIUS = 0.1

CLEAR_SCENE = True
MARK_ORIGINS = True
# -----------------------------------------------------------------------------


def json_to_matrix(rows):
    """4x4 list-of-lists (row-major, as from numpy .tolist()) -> mathutils.Matrix."""
    m = Matrix()
    for i in range(4):
        for j in range(4):
            m[i][j] = rows[i][j]
    return m


def make_solid_material(name, color):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True   # pre-5.x; newer Blender materials are node-based by default
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    return mat


def make_image_material(name, img):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    if bsdf is None:
        return mat
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = img
    cs = getattr(img, "colorspace_settings", None)
    if cs is not None:   # removed in newer Blender; photos default to sRGB anyway
        cs.name = "sRGB"
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    # Also drive emission so the photo is readable regardless of scene lighting.
    em_color = "Emission Color" if "Emission Color" in bsdf.inputs else "Emission"
    if em_color in bsdf.inputs:
        links.new(tex.outputs["Color"], bsdf.inputs[em_color])
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = 1.0
    return mat


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.curves):
        for block in list(coll):
            if block.users == 0:
                coll.remove(block)


def import_obj(path):
    if hasattr(bpy.ops.wm, "obj_import"):
        bpy.ops.wm.obj_import(filepath=path)      # Blender >= 4.2
    else:
        bpy.ops.import_scene.obj(filepath=path)   # older Blender
    selected = list(bpy.context.selected_objects)
    if not selected:
        return None
    if len(selected) > 1:
        bpy.context.view_layer.objects.active = selected[0]
        bpy.ops.object.join()
        return bpy.context.view_layer.objects.active
    return selected[0]


def add_scanner(scanner):
    m = json_to_matrix(scanner["transform"])
    if os.path.exists(SCAN_MODEL):
        obj = import_obj(SCAN_MODEL)
    else:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.3)
        obj = bpy.context.active_object
    if obj is None:
        print("Scanner model missing:", SCAN_MODEL)
        return
    obj.name = scanner["name"]
    obj.location = m.translation
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = m.to_3x3().to_quaternion()
    obj.scale = (SCAN_MODEL_SCALE, SCAN_MODEL_SCALE, SCAN_MODEL_SCALE)


def add_ray(loc):
    origin = Vector(loc["origin"])
    hit = loc.get("hit")
    if hit is not None:
        end = Vector(hit["point"])
        color = (0.1, 0.8, 0.1)   # green = hit
    else:
        end = origin + Vector(loc["direction"]).normalized() * MISS_LENGTH
        color = (0.9, 0.1, 0.1)   # red = miss

    vec = end - origin
    length = vec.length
    if length < 1e-6:
        return
    mid = (origin + end) / 2.0

    bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=RAY_RADIUS,
                                        depth=length, location=mid)
    cyl = bpy.context.active_object
    cyl.name = "ray_" + str(loc.get("match_id", ""))
    cyl.rotation_mode = "QUATERNION"
    cyl.rotation_quaternion = vec.normalized().to_track_quat("Z", "Y")
    mat = make_solid_material("ray_" + str(loc.get("match_id", "")), color)
    cyl.data.materials.append(mat)


def add_origin_marker(origin):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=ORIGIN_MARKER_RADIUS,
                                         location=origin)
    obj = bpy.context.active_object
    obj.name = "camera_origin"
    mat = make_solid_material("camera_origin", (0.1, 0.4, 0.9))
    obj.data.materials.append(mat)


def add_image(loc):
    m = json_to_matrix(loc["image_transform"])
    w, h = loc["image_size"]           # pixels
    scale_x = IMAGE_WIDTH
    scale_y = IMAGE_WIDTH * (h / w)

    bpy.ops.mesh.primitive_plane_add(size=1.0)
    plane = bpy.context.active_object
    plane.name = "image_" + str(loc.get("match_id", ""))
    plane.location = m.translation
    plane.rotation_mode = "QUATERNION"
    plane.rotation_quaternion = m.to_3x3().to_quaternion()
    plane.scale = (scale_x, scale_y, 1.0)

    img_path = loc.get("image_file", "")
    if img_path and os.path.exists(img_path):
        img = bpy.data.images.load(img_path, check_existing=True)
        plane.data.materials.append(make_image_material("mat_" + plane.name, img))
    else:
        plane.data.materials.append(make_solid_material("mat_" + plane.name,
                                                        (0.6, 0.6, 0.6)))


def add_sun():
    data = bpy.data.lights.new("Sun", type="SUN")
    data.energy = 3.0
    obj = bpy.data.objects.new("Sun", data)
    bpy.context.collection.objects.link(obj)
    from math import radians
    obj.rotation_euler = (radians(35), 0, radians(40))


def add_camera(centers):
    if not centers:
        return
    center = sum(centers, Vector()) / len(centers)
    max_d = max((c - center).length for c in centers)
    dist = max(12.0, max_d * 3.0)
    cam_data = bpy.data.cameras.new("Camera")
    cam = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = center + Vector((dist, -dist, dist * 0.6))
    direction = center - cam.location
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = direction.to_track_quat("-Z", "Y")
    bpy.context.scene.camera = cam


def main():
    if not os.path.exists(JSON_PATH):
        print("Raycast JSON not found:", JSON_PATH)
        return
    with open(JSON_PATH) as f:
        data = json.load(f)

    if CLEAR_SCENE:
        clear_scene()
    add_sun()

    centers = []
    origins_seen = {}

    for s in data.get("scanners", []):
        add_scanner(s)

    for loc in data.get("localizations", []):
        origin = Vector(loc["origin"])
        centers.append(origin)
        key = tuple(round(v, 4) for v in loc["origin"])
        if key not in origins_seen:
            origins_seen[key] = origin
        add_ray(loc)
        hit = loc.get("hit")
        if hit is not None:
            centers.append(Vector(hit["point"]))
        if loc.get("image_transform") is not None:
            add_image(loc)

    if MARK_ORIGINS:
        for origin in origins_seen.values():
            add_origin_marker(origin)

    add_camera(centers)

    n_loc = len(data.get("localizations", []))
    n_hit = sum(1 for l in data.get("localizations", []) if l.get("hit") is not None)
    print(f"Loaded {n_loc} localizations ({n_hit} hits) from {JSON_PATH}")


if __name__ == "__main__":
    main()
