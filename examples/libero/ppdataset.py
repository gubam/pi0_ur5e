"""
Minimal example script for converting a dataset to LeRobot format.

We use the Libero dataset (stored in RLDS) for this example, but it can be easily
modified for any other data you have saved in a custom format.

Usage:
uv run examples/libero/convert_libero_data_to_lerobot.py --data_dir /path/to/your/data

If you want to push your dataset to the Hugging Face Hub, you can use the following command:
uv run examples/libero/convert_libero_data_to_lerobot.py --data_dir /path/to/your/data --push_to_hub

Note: to run the script, you need to install tensorflow_datasets:
`uv pip install tensorflow tensorflow_datasets`

You can download the raw Libero datasets from https://huggingface.co/datasets/openvla/modified_libero_rlds
The resulting dataset will get saved to the $HF_LEROBOT_HOME directory.
Running this conversion script will take approximately 30 minutes.
"""

import shutil
from pathlib import Path
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
# import tensorflow_datasets as tfds
import tyro
import json
import cv2  # pip install opencv-python
import numpy as np

REPO_NAME = "gubam/UR5e_dataset_test"  # Name of the output dataset, also used for the Hugging Face Hub

def process_image(frame):
    if frame is None:
        return np.zeros((224, 224, 3), dtype=np.uint8)

    h, w = frame.shape[:2]
    min_side = min(h, w)
    
    # 1. 중앙 좌표 계산
    center_x, center_y = w // 2, h // 2
    
    # 2. Crop 영역 계산 (정사각형)
    offset = min_side // 2
    crop_img = frame[center_y - offset : center_y + offset, 
                     center_x - offset : center_x + offset]

    # 3. Resize (비율이 유지된 상태에서 크기만 조절됨)
    frame_resized = cv2.resize(crop_img, (224, 224), interpolation=cv2.INTER_LINEAR)

    # 4. BGR -> RGB 변환
    return cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)

#home/gubam/Desktop/data2
def main(data_dir: str, *, push_to_hub: bool = False):
    # Clean up any existing dataset in the output directory
    data_path = Path(data_dir)
    
    # 기존 데이터 삭제 후 새로 생성 (덮어쓰기)
    output_path = HF_LEROBOT_HOME / REPO_NAME
    if output_path.exists():
        print(f"기존 데이터셋 폴더를 삭제합니다: {output_path}")
        shutil.rmtree(output_path)

    # Create LeRobot dataset, define features to store
    # OpenPi assumes that proprio is stored in `state` and actions in `action`
    # LeRobot assumes that dtype of image data is `image`
    dataset = LeRobotDataset.create(
        repo_id=REPO_NAME,
        robot_type="ur5e",
        fps=30,
        features={
            "image": {
                "dtype": "image",
                "shape": (224, 224, 3),
                "names": ["height", "width", "channel"],
            },
            "wrist_image": {
                "dtype": "image",
                "shape": (224, 224, 3),
                "names": ["height", "width", "channel"],
            },
            "state": {
                "dtype": "float32",
                "shape": (7,),
                "names": ["state"],
            },
            "actions": {
                "dtype": "float32",
                "shape": (7,),
                "names": ["actions"],
            },
        },
        image_writer_threads=10,
        image_writer_processes=5,
    )
    episode_folders = sorted(
        [p for p in data_path.iterdir() if p.is_dir() and p.name.isdigit()],
        key=lambda x: int(x.name)
    )

    print(f"총 {len(episode_folders)}개의 에피소드 폴더를 찾았습니다.")
    
    for ep_idx, ep_folder in enumerate(episode_folders):
        # ep_folder : 폴더 경로, ep_idx : index
        json_path = ep_folder / "episode.json"

        if not json_path.exists():
            print(f"Skip: {ep_folder} (episode.json 없음)")
            continue
        with open(json_path, "r") as f:
            meta = json.load(f)

        try:
            all_states = np.array(meta["present_joint"], dtype=np.float32)

            all_actions = np.array(meta["target_joint"], dtype=np.float32)
            
            # 지시어 가져오기 (없으면 기본값)
            instruction = meta.get("instruction", "do task")

        except KeyError as e:
            print(f"❌ Error in {ep_folder}: 키를 찾을 수 없음 - {e}")
            continue


        # 비디오 파일 경로 (파일명 확인 필요!)
        video_main_path = str(ep_folder / "front.mp4")
        video_wrist_path = str(ep_folder / "tool_mount_camera.mp4")

        cap_main = cv2.VideoCapture(video_main_path)
        cap_wrist = cv2.VideoCapture(video_wrist_path)

        if not cap_main.isOpened() or not cap_wrist.isOpened():
             print(f" 비디오 열기 실패: {ep_folder}")
             continue
        # 영상 프레임 수 확인
        num_frames = int(cap_main.get(cv2.CAP_PROP_FRAME_COUNT))
        data_len = len(all_states)
        
        print(f"영상 프레임수 : {num_frames}, 조인트 수 : {data_len}")
        # 데이터와 영상 길이 중 짧은 쪽에 맞춤 (안전 장치)
        loop_len = min(num_frames, data_len)
        
        print(f"Processing Episode {ep_folder.name}: {loop_len} frames")
        frames_added = 0
        for i in range(loop_len):
            ret1, frame_main = cap_main.read()
            ret2, frame_wrist = cap_wrist.read()

            if not (ret1 and ret2):
                break

            img_main = process_image(frame_main)
            img_wrist = process_image(frame_wrist)

            dataset.add_frame({
                "image": img_main,
                "wrist_image": img_wrist,
                "state": all_states[i],     # 현재 관절값
                "actions": all_actions[i],  # 목표 관절값 (다음 프레임의 state)
                "task": instruction,
            })
            frames_added += 1
        cap_main.release()
        cap_wrist.release()

        # 데이터가 유효하게 들어갔을 때만 저장
        if frames_added > 0:
            dataset.save_episode()


    # # Loop over raw Libero datasets and write episodes to the LeRobot dataset
    # # You can modify this for your own data format
    # raw_dataset = tfds.load(raw_dataset_name, data_dir=data_dir, split="train")
    # for episode in raw_dataset:
    #     for step in episode["steps"].as_numpy_iterator():
    #         dataset.add_frame(
    #             {
    #                 "image": step["observation"]["image"],
    #                 "wrist_image": step["observation"]["wrist_image"],
    #                 "state": step["observation"]["state"],
    #                 "actions": step["action"],
    #                 "task": step["language_instruction"].decode(),
    #             }
    #         )
    #     dataset.save_episode()

    # # Optionally push to the Hugging Face Hub
    if push_to_hub:
        dataset.push_to_hub(
            tags=["pi0", "ur5e"],
            private=False,
            push_videos=True,
            license="apache-2.0",
        )


if __name__ == "__main__":
    tyro.cli(main)
