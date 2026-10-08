import json

import numpy as np
import trimesh

import panoramic_point_to_scan
from helpers import DataSource


def raycast(test_file_path, point_cloud_filename):
    """Match the phone images to the panorama, build world rays and cast them
    against the point cloud.

    Returns (localizations, images, points, colors):
      localizations: list of dicts, one per match: match_id, image, image_file,
                     pano_image, image_size [W, H], origin, direction, hit
                     (hit is None or {point, normal, distance}).
      images: the (downscaled) phone images, for the trimesh viewer.
      points, colors: the raw point cloud.
    """
    ds = DataSource(test_file_path + "out/matches_pano_dcim/matches.json")
    with open(test_file_path + "pano/scanner_poses.json") as f:
        camera_poses = json.load(f)

    localizations = []
    images = []
    origins = []
    rays = []
    for match in ds["matches"]:
        print("Casting " + str(match.get("match_id")))
        img_a_id = match["image_a"]
        img_b_id = match["image_b"]
        img_a = ds.get_image(img_a_id)
        img_b = ds.get_image(img_b_id)
        origin, ray = panoramic_point_to_scan.match_to_geometry(match, img_a, img_b, camera_poses)
        origins.append(origin)
        rays.append(ray)
        images.append(img_b)
        localizations.append({
            "match_id": match.get("match_id"),
            "image": img_b_id,
            "image_file": ds["image_set_b"][img_b_id]["filepath"],
            "pano_image": img_a_id,
            "image_size": [int(img_b.shape[1]), int(img_b.shape[0])],
        })

    results, points, colors = panoramic_point_to_scan.raycast_rays(origins, rays, point_cloud_filename)

    for loc, origin, ray, hit in zip(localizations, origins, rays, results):
        loc["origin"] = np.asarray(origin, dtype=float).tolist()
        loc["direction"] = np.asarray(ray, dtype=float).tolist()
        loc["hit"] = None if hit is None else {
            "point": hit["point"].tolist(),
            "normal": hit["normal"].tolist(),
            "distance": hit["distance"],
        }

    return localizations, images, points, colors


def visualize(localizations, images, points, colors,
              reference_model_path=None, reference_model_transform=None):
    """Show the raycasts in the trimesh/pyglet viewer (blocking)."""
    pc = trimesh.points.PointCloud(points, colors)
    origins = [np.array(l["origin"]) for l in localizations]
    rays = [np.array(l["direction"]) for l in localizations]
    out_3d_points = [
        (np.array(l["hit"]["point"]), np.array(l["hit"]["normal"])) if l["hit"] is not None else None
        for l in localizations
    ]
    panoramic_point_to_scan.visualize(pc, rays, out_3d_points, origins, images=images,
                                      reference_model_path=reference_model_path,
                                      reference_model_transform=reference_model_transform)


def _image_plane_transform(origin, hit):
    """4x4 transform placing an image plane at `hit`, facing the camera at `origin`.

    Local axes (matrix columns): +x = image right, +y = image up (as close to
    world up as possible), +z = plane normal pointing toward the camera.
    """
    z = origin - hit
    z = z / np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:  # ray pointing straight up/down
        x = np.array([1.0, 0.0, 0.0])
    else:
        x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, 0] = x
    m[:3, 1] = y
    m[:3, 2] = z
    m[:3, 3] = hit
    return m


def export_results(test_file_path, point_cloud_filename, localizations, path=None):
    """Write the raycast results to a JSON file for visualization in Blender."""
    if path is None:
        path = test_file_path + "out/raycast_results.json"

    with open(test_file_path + "pano/scanner_poses.json") as f:
        scanner_poses = json.load(f)

    scanners = []
    for name, scanner in scanner_poses.items():
        pose = scanner["pose"]
        position = pose["translation"]
        m = np.eye(4)
        m[:3, :3] = trimesh.transformations.quaternion_matrix(pose["rotation"])[:3, :3]
        m[:3, 3] = position
        scanners.append({
            "name": name,
            "position": list(position),
            "transform": m.tolist(),
        })

    out_localizations = []
    for loc in localizations:
        out = dict(loc)
        if loc["hit"] is not None:
            out["image_transform"] = _image_plane_transform(
                np.array(loc["origin"]), np.array(loc["hit"]["point"])).tolist()
        else:
            out["image_transform"] = None
        out_localizations.append(out)

    result = {
        "source": {
            "test_file_path": test_file_path,
            "matches_file": test_file_path + "out/matches_pano_dcim/matches.json",
            "point_cloud": point_cloud_filename,
        },
        "scanners": scanners,
        "localizations": out_localizations,
    }
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote {path} ({len(out_localizations)} localizations)")
    return path


if __name__ == "__main__":
    test_file_path = "C:/dev/liloc/data/rub_parkhaus/"
    point_cloud_filename = test_file_path + "pc/RUB_Parkhaus_2025-03-24_gesamt_10cm.e57"

    localizations, images, points, colors = raycast(test_file_path, point_cloud_filename)
    # Export before opening the blocking viewer, so the JSON is written either way
    export_results(test_file_path, point_cloud_filename, localizations)
    visualize(localizations, images, points, colors)
