import itertools

import numpy as np
import pye57
import trimesh
import trimesh.scene
import trimesh.viewer
import trimesh.visual
import trimesh.path
import trimesh.path.entities
from trimesh.transformations import translation_matrix, rotation_matrix, translation_from_matrix

from cylinder_cast import cylinder_cast
from image_plane import ImagePlane

scanner_viz_scale = 1.5

# Raycast tube parameters (m); RAYCAST_LENGTH doubles as the "max range" where
# miss images are placed in the viewers.
RAYCAST_LENGTH = 20.0
RAYCAST_RADIUS = 0.3

pc_cache = {}

def _read_e57(pc_e57: pye57.E57, bb_size=-1):
    header = pc_e57.get_header(0)
    if header.guid in pc_cache:
        return pc_cache[header.guid]
    print("Point count:", header.point_count)
    print("PC Rotation matrix:", header.rotation_matrix)
    print("PC Translation matrix:", header.translation)
    scanner_tr = header.translation

    print("Reading data...")
    pc_data = pc_e57.read_scan(0, colors=True, ignore_missing_fields=True)
    print("Fields available:", pc_data.keys())
    print(len(pc_data["cartesianX"]), "points read, type", pc_data["cartesianX"].dtype)
    points = np.vstack((
        pc_data["cartesianX"],
        pc_data["cartesianY"],
        pc_data["cartesianZ"])).transpose()
    colors = np.vstack((
        pc_data["colorRed"],
        pc_data["colorGreen"],
        pc_data["colorBlue"],
        np.ones(pc_data["colorRed"].shape, dtype=np.uint8) * 255)).transpose()

    print("points:", points.shape)
    print("colors:", colors.shape)
    if bb_size > 0:
        bounding_box = np.array(((scanner_tr[0] - bb_size, scanner_tr[1] - bb_size, scanner_tr[2] - bb_size),
                                 (scanner_tr[0] + bb_size, scanner_tr[1] + bb_size, scanner_tr[2] + bb_size)))
        print(bounding_box)
        points_in_bb = np.where((points[..., 0] > bounding_box[0][0]) & (points[..., 0] < bounding_box[1][0]) &
                                (points[..., 1] > bounding_box[0][1]) & (points[..., 1] < bounding_box[1][1]) &
                                (points[..., 2] > bounding_box[0][2]) & (points[..., 2] < bounding_box[1][2])
                                )
        print(points_in_bb, len(points_in_bb))
        points = points[points_in_bb]
        colors = colors[points_in_bb]

    pc_cache[header.guid] = (points, colors)
    return points, colors

"""Author: ChatGPT"""
def dict_to_camera_matrix(cam_dict):
    # --- Intrinsic matrix ---
    intr = cam_dict['intrinsics']
    fx = intr['focalLengthPixelsX']
    fy = intr['focalLengthPixelsY']
    px = intr['imageWidth']
    py = intr['imageHeight']
    cx = intr['principalPointX']
    cy = intr['principalPointY']
    K = np.array([
        [fx/px*2, 0,   0],
        [0,  fy/py*2,  0],
        [0,  0,   1]
    ])

    # --- Extrinsic matrix ---
    pose = cam_dict['pose']
    rw, rx, ry, rz = pose['rw'], pose['rx'], pose['ry'], pose['rz']
    tx, ty, tz = pose['tx'], pose['ty'], pose['tz']

    # Normalize quaternion
    norm = np.sqrt(rw**2 + rx**2 + ry**2 + rz**2)
    rw, rx, ry, rz = rw/norm, rx/norm, ry/norm, rz/norm

    # Quaternion to rotation matrix
    R = trimesh.transformations.quaternion_matrix([rw,rx,ry,rz])
    v = np.array([tx, ty, tz])
    t = trimesh.transformations.translation_matrix(v)

    # [R|t] (3x4)
    #Rt = np.hstack((R, t))

    # Camera matrix
    # P = K @ R
    return K, t @ R, v

def match_to_geometry(match, img_a, img_b, camera_poses):
    """Map the phone image center into the matched panorama image and
    unproject it with the panorama camera.

    Returns (origin, ray, phone_img_id): `origin` is the panorama camera
    position, `ray` the world-space ray through the mapped point.
    """
    mat = np.array(match["matrix"])

    #a_to_b = cv2.warpPerspective(img_b, np.linalg.inv(mat), (img_a.shape[1], img_a.shape[0]))
    #overlay = cv2.addWeighted(img_a, 0.5, a_to_b, 0.5, 0)

    #cv2.imshow("debug", overlay)
    #cv2.waitKey(1000)
    # print(pts)

    # mat maps a -> b, so we need the phone -> panorama direction: mat when
    # a is the phone, matrix_inv when b is the phone. Use the directly fitted
    # matrix_inv when available (it is not exactly the algebraic inverse).
    mat_b2a = np.array(match["matrix_inv"]) if "matrix_inv" in match else np.linalg.inv(mat)

    # The panorama is the image that has a camera pose; the phone is the
    # other one. Their a/b roles differ between datasets.
    cam_files = {l["file"].split(".")[0]
                 for s in camera_poses.values() for l in s["images"]}
    pano_is_a = match["image_a"] in cam_files
    pano_is_b = match["image_b"] in cam_files
    if pano_is_a == pano_is_b:
        raise KeyError(f"expected exactly one of {match['image_a']} / "
                       f"{match['image_b']} to be a panorama camera image")
    pano_img_id = match["image_a"] if pano_is_a else match["image_b"]
    phone_img_id = match["image_b"] if pano_is_a else match["image_a"]
    img_pano = img_a if pano_is_a else img_b
    img_phone = img_b if pano_is_a else img_a
    h_phone2pano = mat if pano_is_b else mat_b2a

    # Map the phone image center into the panorama image.
    # Homography points are normalized by each image's max dimension: (x=col/s, y=row/s)
    s_ph = np.max(img_phone.shape[:2])
    phone_center = np.array([[img_phone.shape[1] / 2 / s_ph, img_phone.shape[0] / 2 / s_ph, 1]])
    r = h_phone2pano @ phone_center.T
    r = r / r[2]  # perspective divide

    # Panorama pixel (u, v) -> camera frame: x = image right, y = image up, z = back
    s_pa = np.max(img_pano.shape[:2])
    W_pa, H_pa = img_pano.shape[1], img_pano.shape[0]
    r_c = np.array([[2 * r[0, 0] * s_pa / W_pa - 1],
                    [1 - 2 * r[1, 0] * s_pa / H_pa],
                    [-1.0]])

    point_cloud_name = list(filter(lambda v: pano_img_id in list(map(lambda l: l["file"].split(".")[0],camera_poses[v]["images"])), camera_poses.keys()))[0]
    #print(f"Looking for point cloud {point_cloud_filename}")
    point_cloud_data = camera_poses[point_cloud_name]
    scan_img_mat_int, scan_img_mat_ext, origin = dict_to_camera_matrix(list(filter(lambda l: l["file"].startswith(pano_img_id), point_cloud_data["images"]))[0])
    ray = transform_points(r_c, scan_img_mat_ext, scan_img_mat_int)[0]
    return origin, ray, phone_img_id



def transform_points(points, scan_img_mat_ext, scan_img_mat_int):
    #r = np.array([[0, 0, -1],
    #              [-1, -1, -1], [0, -1, -1], [1, -1, -1],
    #              [-1, 0, -1], [0, 0, -1], [1, 0, -1],
    #              [-1, 1, -1], [0, 1, -1], [1, 1, -1]]).transpose()
    print("Scan img point: " + str(points))
    print("Scan mat: " + str(scan_img_mat_int) + "\n" + str(scan_img_mat_ext))
    s = np.linalg.inv(scan_img_mat_int) @ points
    s = trimesh.transformations.transform_points(s.T, scan_img_mat_ext, translate=False).T
    rays = []
    for i in range(s.shape[1]):
        v = s[..., i].reshape(-1)
        v /= np.linalg.norm(v)
        rays.append(v)
    print("Transformed points:", rays)
    return rays

def raycast_rays(origins: list, rays: list, point_cloud_filename: str):
    """Cast each (origin, ray) against the point cloud.

    Returns (results, points, colors) where results[i] is None (miss) or a dict
    with "point", "normal" and "distance" (world coordinates, distance from
    origin to hit). points/colors are the raw cloud, for visualization/export.
    """
    pc_e57 = pye57.E57(point_cloud_filename)
    points, colors = _read_e57(pc_e57)

    results = []
    for origin, ray in zip(origins, rays):
        hit = find_ray(ray, points, origin)
        if hit is None:
            results.append(None)
        else:
            point, normal = hit
            origin = np.asarray(origin, dtype=float)
            point = np.asarray(point, dtype=float)
            results.append({
                "point": point,
                "normal": np.asarray(normal, dtype=float),
                "distance": float(np.linalg.norm(point - origin)),
            })
    return results, points, colors

def visualize(pc, rays, out_3d_points, origins, images=None, reference_model_path=None, reference_model_transform=None):
    trimesh.Trimesh()
    scene: trimesh.scene.Scene = trimesh.scene.Scene()
    scene.add_geometry(pc, "pointcloud")
    for index, (out, ray, origin) in enumerate(itertools.zip_longest(out_3d_points, rays, origins)):
        ray = np.asarray(ray, dtype=float)
        ray = ray / np.linalg.norm(ray)
        if out is None:
            # No hit: place the image at max range so the ray direction is still visible
            out_pt = origin + ray * RAYCAST_LENGTH
            out_normal = -ray
        else:
            (out_pt, out_normal) = out
            out_normal = -ray
        ray_path = trimesh.load_path([origin, out_pt])
        print("Placing image at", out_pt, out_normal)

        if out is not None:
            closest_point_viz = trimesh.primitives.Sphere(radius=0.1, center=out_pt)
            closest_point_viz.visual = trimesh.visual.ColorVisuals()
            closest_point_viz.visual.face_colors = np.array([255, 0, 0, 255] * len(closest_point_viz.faces)).reshape(
                len(closest_point_viz.faces), 4)
            scene.add_geometry(closest_point_viz)

            laser_scanner_viz = trimesh.load_mesh("example/rtc_360_model.obj").apply_scale(
                scanner_viz_scale).apply_translation(origin)
            scene.add_geometry(laser_scanner_viz)

        if images is not None and len(images) > index:
            image_viz = (ImagePlane(images[index])
                        # .apply_transform(rotation_matrix(-np.pi / 2, [1, 0, 0]))
                        # .apply_transform(rotation_matrix(-np.pi / 2, [0, 1, 0]))
                        # .apply_transform(rotation_matrix(np.pi, [0, 0, 1]))
                        .apply_transform(look_at_matrix(out_normal, np.array([0, 0, 1])).transpose())  # why transpose? idk
                        .apply_transform(translation_matrix(out_pt))
                        .apply_transform(translation_matrix(out_normal))
                        )
            scene.add_geometry(image_viz)

        # scene.add_geometry(cast_cylinder)
        scene.add_geometry(ray_path)

    arr_x = trimesh.load_path([np.array((0, 0, 0)), np.array((1, 0, 0))])
    arr_x.colors = [(255, 0, 0, 255)]
    arr_y = trimesh.load_path([np.array((0, 0, 0)), np.array((0, 1, 0))])
    arr_y.colors = [(0, 255, 0, 255)]
    arr_z = trimesh.load_path([np.array((0, 0, 0)), np.array((0, 0, 1))])
    arr_z.colors = [(0, 0, 255, 255)]
    scene.add_geometry([arr_x, arr_y, arr_z])

    #for c in debug_cast_cylinders:
    #    scene.add_geometry(c)

    if reference_model_path is not None:
        reference_model = trimesh.load_mesh(reference_model_path)
        if reference_model_transform is not None:
            if type(reference_model) is list:
                for m in reference_model:
                    m.apply_transform(reference_model_transform)
            else:
                reference_model.apply_transform(reference_model_transform)
        scene.add_geometry(reference_model, "reference_model")
        

    viewer: trimesh.viewer.SceneViewer = trimesh.viewer.SceneViewer(scene, start_loop=False)
    import pyglet
    global show_pc
    show_pc = True

    def on_key_press(symbol, modifiers):
        if symbol == pyglet.window.key.X:
            global show_pc
            show_pc = not show_pc
            set_pc_visibility(show_pc)
            return True
        
    def set_pc_visibility(show_pc):
            if not show_pc:
                viewer.hide_geometry("pointcloud")
                viewer.unhide_geometry("reference_model")
            else:
                viewer.unhide_geometry("pointcloud")
                viewer.hide_geometry("reference_model")

    set_pc_visibility(show_pc)
    viewer.push_handlers(on_key_press)
    viewer.reset_view()
    pyglet.app.run()

#debug_cast_cylinders = []


def visualize_scanners(point_cloud_filename: str, scanner_data: dict) -> trimesh.Scene:
    pc_e57 = pye57.E57(point_cloud_filename)
    scene: trimesh.scene.Scene = trimesh.scene.Scene()

    points, colors = _read_e57(pc_e57)
    pc = trimesh.points.PointCloud(points, colors)
    scene.add_geometry(pc, "pointcloud")

    for scanner_name, scanner in scanner_data.items():
        origin = scanner["pose"]["translation"]
        rotation = scanner["pose"]["rotation"]
        smat = trimesh.transformations.scale_matrix(scanner_viz_scale)
        tmat = trimesh.transformations.translation_matrix(origin)
        rmat = trimesh.transformations.quaternion_matrix(rotation)
        print(f"Placing {scanner_name} at {origin}")
        mat = tmat @ rmat @ smat
        laser_scanner_viz = trimesh.load_mesh("example/rtc_360_model.obj")
        scene.add_geometry(laser_scanner_viz, node_name=scanner_name, transform=mat)
        # scene.add_geometry(trimesh.path.entities.Text(0,scanner_name, 1), parent_node_name=scanner_name, transform=trimesh.transformations.translation_matrix((0,0,2)))

        # find front img
        try:
            front = next(filter(lambda x: x.get("facing", "") == "01_right", scanner["images"]))
        except StopIteration:
            continue

        fpose = front["pose"]
        fquat = (fpose["rw"], fpose["rx"],fpose["ry"], fpose["rz"])
        ftr = (fpose["tx"], fpose["ty"], fpose["tz"])

        ftmat = trimesh.transformations.translation_matrix(ftr)
        frmat = trimesh.transformations.quaternion_matrix(fquat)

        fmat = ftmat @ frmat

        xarrow = trimesh.load_path(trimesh.transformations.transform_points([np.array([0,0,0]), np.array([-1,0,0])], fmat))
        yarrow = trimesh.load_path(trimesh.transformations.transform_points([np.array([0,0,0]), np.array([0,-1,0])], fmat))
        zarrow = trimesh.load_path(trimesh.transformations.transform_points([np.array([0,0,0]), np.array([0,0,-3])], fmat))
        print(xarrow.vertices)
        scene.add_geometry(xarrow, node_name=scanner_name + "_front_x", )
        scene.add_geometry(yarrow, node_name=scanner_name + "_front_y", )
        scene.add_geometry(zarrow, node_name=scanner_name + "_front_z", )

        intr = front['intrinsics']
        fx = intr['focalLengthPixelsX']
        fy = intr['focalLengthPixelsY']
        px = intr['imageWidth']
        py = intr['imageHeight']
        cx = intr['principalPointX']
        cy = intr['principalPointY']
        K = np.array([
            [fx / px * 2, 0, 0],
            [0, fy / py * 2, 0],
            [0, 0, 1]
        ])

        im_points = np.array([[0,0,-1], [-1,-1,-1], [-1,1,-1], [1,-1,-1], [1,1,-1]])
        cam_points = (np.linalg.inv(K) @ im_points.T).T

        for c in cam_points:
            points = trimesh.transformations.transform_points([np.array([0,0,0]), c], fmat)
            arrow = trimesh.load_path(points)
            scene.add_geometry(arrow)

    return scene


def find_ray(ray, points, scanner_tr):
    """Cast a cylinder (RAYCAST_LENGTH x RAYCAST_RADIUS) from scanner_tr along ray.

    Returns (point, normal) of the first cloud point inside the tube, or None.
    """
    hit = cylinder_cast(points, scanner_tr, ray, length=RAYCAST_LENGTH, radius=RAYCAST_RADIUS)
    if hit is None:
        print("No points in cylinder for", ray)
        return None
    return hit.point, hit.normal


def find_point(in_2d_point, points, scanner_tr, scanner_rot):
    # image_dimensions = np.array([8192, 3393])
    # image_point = in_2d_point 
    # image_point = np.array([0, image_dimensions[1]/4+100])*2
    yaw_offset = 0
    ray_yaw = np.pi / 2 + in_2d_point[0] * np.pi * 2 + np.deg2rad(yaw_offset)
    ray_pitch = in_2d_point[1] * np.pi - np.pi / 2
    # Spherical to cartesian
    ray_direction = np.array([1, 0, 0, 0])
    print("Ray pitch/yaw (deg):", np.rad2deg(ray_pitch), np.rad2deg(ray_yaw))
    ray_rotation = rotation_matrix(ray_pitch, [0, 1, 0]) @ np.linalg.inv(scanner_rot) @ rotation_matrix(ray_yaw,
                                                                                                        [0, 0, 1])
    ray_direction = (ray_direction @ ray_rotation)[:3]
    ray_origin = scanner_tr

    print("Ray:", ray_origin, ray_direction)
    # ray_path = trimesh.load_path([ray_origin, ray_origin + ray_direction * 15])

    cast_length = 20
    cast_radius = 0.1
    cast_origin = translation_matrix(ray_origin + ray_direction * (cast_length / 2))
    print("base_rot", trimesh.transformations.euler_from_matrix(scanner_rot))
    cast_cylinder = (trimesh.primitives.Cylinder(radius=cast_radius, height=cast_length)
                     .apply_transform(rotation_matrix(-np.pi / 2, [0, 1, 0]))
                     .apply_transform(cast_origin @ np.linalg.inv(ray_rotation)))

    print("Finding closest point...")
    points_in_cylinder = points[cast_cylinder.contains(points)]
    n_points_in_cylinder = points_in_cylinder.shape[0]
    if n_points_in_cylinder > 0:
        print("Points in cylinder =", n_points_in_cylinder)
        point_distance = trimesh.points.point_plane_distance(points_in_cylinder, ray_origin, ray_direction)
        closest_points_indices = np.argsort(point_distance)
        closest_point = points_in_cylinder[closest_points_indices[0], ...]
        
        # quick and dirty normal estimation
        second_closest_point = points_in_cylinder[closest_points_indices[1], ...]
        third_closest_point = points_in_cylinder[closest_points_indices[2], ...]
        normal = np.cross(closest_point - second_closest_point, closest_point - third_closest_point)
        normal /= np.linalg.norm(normal)
        if np.dot(normal, ray_origin - closest_point) < 0:
            normal *= -1  # flip if facing away from the ray origin

        print("Closest point =", closest_point)
        return closest_point, normal
    return None

def look_at_matrix(vec: np.ndarray, up: np.ndarray) -> np.ndarray:
        z = vec / np.linalg.norm(vec)
        up = up / np.linalg.norm(up)
        x = np.cross(up, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        m = np.array(
            [[x[0], y[0], z[0], 0],
            [x[1], y[1], z[1], 0],
            [x[2], y[2], z[2], 0],
            [0, 0, 0, 1]])#.transpose()
        return m

if __name__ == '__main__':
    import argparse
    import pathlib
    import json

    parser = argparse.ArgumentParser(description="Runs Services")
    parser.add_argument("-i", "--inputPath", type=pathlib.Path, nargs='+', default=".",
                        help="Path to input data")
    parser.add_argument("-o", "--outputPath", type=pathlib.Path, default="/tmp/outputData",
                        help="Path to output directory")

    parser.add_argument("point_cloud_filename", metavar="pc_file", type=pathlib.Path,
                        help="Point cloud file in e57 format")
    parser.add_argument("image_points_json", metavar="img_loc_file", type=pathlib.Path,
                        help="")

    args = parser.parse_args()
    input_path = pathlib.Path(args.inputPath)
    output_path = pathlib.Path(args.outputPath)

    pc_path = input_path / pathlib.Path(args.point_cloud_filename)
    json_input_path = input_path / pathlib.Path(args.image_points_json)
    with open(json_input_path) as f:
        image_points_json = json.load(f)

    in_points = [np.array(j["center_point"]) for j in image_points_json]
    out_points = find_all_points(in_points, str(pc_path), show=False)
    print(out_points)

    for j, pt in zip(image_points_json, out_points):
        j["center_3d"] = pt.tolist()

    if not output_path.exists():
        output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / "out.json", 'w') as f:
        json.dump(image_points_json, f)
