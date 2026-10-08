import panoramic_point_to_scan
import numpy as np
import json


from helpers import DataSource
def raycast_and_visualize(test_file_path, point_cloud_filename):

    point_cloud_filename = test_file_path + "/pc/RUB_Parkhaus_2025-03-24_gesamt_10cm.e57"
    model_file_name = test_file_path + "model/parkhaus_ransac.obj"
    #model_transform = np.linalg.inv(np.array([
    #        [0.309558212757, -0.950880110264, 0.000880334934, 8.538056373596],
    #        [0.950873732567, 0.309559375048, 0.003477090737, -52.835781097412],
    #        [-0.003578812117, -0.000239274566, 0.999993562698, 56.598762512207],
    #        [0.000000000000, 0.000000000000, 0.000000000000, 1.000000000000]]
    #    ))

    ds = DataSource(test_file_path + "out/matches_pano_dcim/matches.json")

    in_img_path = test_file_path + "DCIM/DSC_0036.JPG"
    #in_img_overlay_path = test_file_path + "img_raw/PXL_20240107_110925984.jpg"

    with open(test_file_path + "pano/scanner_poses.json") as f:
        camera_poses = json.load(f)

    pts = np.float32([[[0.5, 0.5]]])

    #matcher = CrossMatching(glob.glob(test_file_path + "pano/*.jpg"), glob.glob(test_file_path + "DCIM/*.jpg"), matcher=XFeatMatcher())
    #matcher.find_features()
    #matcher.find_matches()
    origins = []
    rays = []
    images = []
    for results in ds["matches"]:
        print("Casting " + str(results))
        img_a_id = results["image_a"]
        img_b_id = results["image_b"]
        img_a = ds.get_image(img_a_id)
        img_b = ds.get_image(img_b_id)
        origin, ray = panoramic_point_to_scan.match_to_geometry(results, img_a, img_b, camera_poses)
        origins.append(origin)
        rays.append(ray)
        images.append(img_b)

    panoramic_point_to_scan.find_rays(
        origins,
        rays,
        point_cloud_filename,
        show=True,
        images=images,
        #reference_model_path=model_file_name,
        #reference_model_transform=pose_dict_to_matrix(point_cloud_data["pose"])
    )
    # scene = panoramic_point_to_scan.visualize_scanners(point_cloud_filename, camera_poses)
    # scene.show()




if __name__ == "__main__":
    test_file_path = "C:/dev/liloc/data/rub_parkhaus/"
    point_cloud_filename = test_file_path + "/pc/RUB_Parkhaus_2025-03-24_gesamt_10cm.e57"

    raycast_and_visualize(test_file_path, point_cloud_filename)

