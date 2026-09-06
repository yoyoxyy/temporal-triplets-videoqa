import cv2
import os
from tqdm import tqdm


def extract_frames_from_videos(video_dir, output_dir, num_frames=15):
    os.makedirs(output_dir, exist_ok=True)
    video_files = [f for f in os.listdir(video_dir) if f.endswith('.avi')]
    failed_videos = []

    for video_file in tqdm(video_files, desc="总进度", unit="视频"):
        video_path = os.path.join(video_dir, video_file)
        video_name = os.path.splitext(video_file)[0]
        cap = cv2.VideoCapture(video_path)

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0 or not cap.isOpened():
            print(f"跳过无法读取的视频：{video_file}")
            failed_videos.append(video_file)
            continue

        interval = max(int(total_frames / num_frames), 1)
        video_output_dir = os.path.join(output_dir, video_name)
        os.makedirs(video_output_dir, exist_ok=True)

        print(f"\n正在处理视频：{video_file}（总帧数: {total_frames}, 抽每 {interval} 帧）")

        frame_id = 0
        saved_count = 0

        with tqdm(total=num_frames, desc=f"抽帧 {video_name}", unit="帧", leave=False) as pbar:
            while cap.isOpened() and saved_count < num_frames:
                ret, frame = cap.read()
                if not ret or frame is None or frame.shape[0] == 0 or frame.shape[1] == 0:
                    frame_id += 1
                    continue

                if frame_id % interval == 0:
                    frame_name = f"{video_name}_frame_{saved_count + 1}.jpg"
                    save_path = os.path.join(video_output_dir, frame_name)
                    try:
                        cv2.imwrite(save_path, frame)
                        saved_count += 1
                        pbar.update(1)
                    except Exception as e:
                        print(f"写入帧出错，跳过：{e}")

                frame_id += 1

        cap.release()
        print(f"抽取完成：{saved_count} 帧保存到 {video_output_dir}")

    if failed_videos:
        with open("failed_videos.txt", "w") as f:
            for name in failed_videos:
                f.write(name + '\n')
        print(f"\n共 {len(failed_videos)} 个视频无法读取，已记录到 failed_videos.txt")

video_dir = "/root/autodl-tmp/msvd_video"
output_dir = "/root/autodl-tmp/msvd_frame"

extract_frames_from_videos(video_dir, output_dir, num_frames=8)