import glob, os, torch
from depth_anything_3.api import DepthAnything3
import numpy as np
from tqdm import tqdm
device = torch.device("cuda")
model = DepthAnything3.from_pretrained(
    pretrained_model_name_or_path="/home/dm/DMWORK/junlinp/Depth-Anything-3/checkpoints/DA3NESTED-GIANT-LARGE/",
    local_files_only=True
)

model = model.to(device=device)
def model_infer(image_paths):
    prediction = model.inference(
        image_paths,
    )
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

def convert_ego(gt_pose):
    T_origin = gt_pose[0, :, :]
    ego_poses = []
    for i in range(gt_pose.shape[0]):
        pose = gt_pose[i, :, :]
        delta = np.linalg.inv(T_origin) @ pose
        ego_poses.append(delta)
    return np.array(ego_poses)

data_input_dir = "/mnt/nas/share-all/junlinp/PublicDataSet/KITTI/color/dataset/sequences/00"
example_path = f"{data_input_dir}/image_2"
images = sorted(glob.glob(os.path.join(example_path, "*.png")))
window_size=10
rotation_error = []
translation_error = []
for start_index in tqdm(range(50)):
    image_paths = images[start_index:start_index+window_size]    
    model_predict_pose = model_infer(image_paths)
    trajectory_dir = os.path.join(data_input_dir, "trajectory")
    os.makedirs(trajectory_dir, exist_ok=True)
    save_path = os.path.join(trajectory_dir, f"{start_index:06d}.npy")
    np.save(save_path, model_predict_pose, allow_pickle=True)

#print(f"rotation error : {np.mean(np.array(rotation_error))}")
#print(f"translation error : {np.mean(np.array(translation_error))}")

