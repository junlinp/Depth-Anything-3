import glob, os, torch
from depth_anything_3.api import DepthAnything3
import numpy as np
from tqdm import tqdm

def load_gt_poses(file_path):
    gt_poses = []
    with open(file_path, "r") as f:
        lines = f.readlines()
    for line in lines:
        items = line.split(' ')
        items = [float(item) for item in items]
        Rt = np.array(items).reshape(3, 4)
        T = np.eye(4)
        T[:3, :4] = Rt
        gt_poses.append(T)
    return np.array(gt_poses)

gt_poses = load_gt_poses("/mnt/nas/share-all/junlinp/PublicDataSet/KITTI/color/dataset/sequences/00/poses.txt")

device = torch.device("cuda")
model = DepthAnything3.from_pretrained(
    pretrained_model_name_or_path="/home/dm/DMWORK/junlinp/Depth-Anything-3/checkpoints/DA3NESTED-GIANT-LARGE/",
    local_files_only=True
)

model = model.to(device=device)
#example_path = "assets/examples/SOH"

def model_infer(image_paths):
    prediction = model.inference(
        image_paths,
    )
    # prediction.processed_images : [N, H, W, 3] uint8   array
    #print(prediction.processed_images.shape)
    ## prediction.depth            : [N, H, W]    float32 array
    #print(prediction.depth.shape)  
    ## prediction.conf             : [N, H, W]    float32 array
    #print(prediction.conf.shape)  
    ## prediction.extrinsics       : [N, 3, 4]    float32 array # opencv w2c or colmap format
    #print(prediction.extrinsics.shape)
    ## prediction.intrinsics       : [N, 3, 3]    float32 array
    #print(prediction.intrinsics.shape)

    #print(f"intrinsics : {prediction.intrinsics}")
    #print(f"prediction.extrinsics : {prediction.extrinsics}")

    prediction_extrinsics = prediction.extrinsics

    camera_to_world = []
    for i in range(prediction_extrinsics.shape[0]):
        R = prediction_extrinsics[i, :3, :3]
        t = prediction_extrinsics[i, :3, 3]

        T = np.eye(4)
        T[:3, :3] = R.T
        T[:3, 3] = -R.T @ t
        camera_to_world.append(T)
    camera_to_world = np.array(camera_to_world)
    return camera_to_world
    #print(f"camera_to_world : {camera_to_world}")

def convert_ego(gt_pose):
    T_origin = gt_pose[0, :, :]

    ego_poses = []
    for i in range(gt_pose.shape[0]):
        pose = gt_pose[i, :, :]

        delta = np.linalg.inv(T_origin) @ pose
        ego_poses.append(delta)

    return np.array(ego_poses)

def compare(gt_pose, model_predict):
    assert gt_pose.shape[0] == model_predict.shape[0]

    r_error = []
    t_error = []
    for i in range(gt_pose.shape[0]):
        gt = gt_pose[i, :, :]
        predict = model_predict[i, :, :]

        delta = np.linalg.inv(gt) @ predict
        trace_R = np.trace(delta[:3, :3])
        cos_theta = (trace_R - 1) / 2.0
        cos_theta = np.clip(cos_theta, -1.0, 1.0)
        rotation_error = np.degrees(np.arccos(cos_theta))
        translation_error = np.linalg.norm(delta[:3, 3])
        r_error.append(rotation_error)
        t_error.append(translation_error)
    return np.mean(np.array(r_error)), np.mean(np.array(t_error))

example_path = "/mnt/nas/share-all/junlinp/PublicDataSet/KITTI/color/dataset/sequences/00/image_2"
images = sorted(glob.glob(os.path.join(example_path, "*.png")))


window_size=10

rotation_error = []
translation_error = []
for start_index in tqdm(range(10)):
    image_paths = images[start_index:start_index+window_size]    
    gt_pose = gt_poses[start_index:start_index+window_size]
    model_predict_pose = model_infer(image_paths)
    gt_pose = convert_ego(gt_pose)
    #print(f"gt_pose : {gt_pose}")
    #print(f"model_predict_pose : {model_predict_pose}")
    rotation_mean_deg, translation_mean_meter = compare(gt_pose, model_predict_pose)
    print(f"Index : {start_index}, rotation:{rotation_mean_deg}, translation:{translation_mean_meter}")
    rotation_error.append(rotation_mean_deg)
    translation_error.append(translation_mean_meter)

print(f"rotation error : {np.mean(np.array(rotation_error))}")
print(f"translation error : {np.mean(np.array(translation_error))}")

