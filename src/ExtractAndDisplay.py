import cv2
import mediapipe as mp
import os
import csv
import numpy as np # 用于创建黑色画布

from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions
from mediapipe.tasks.python.vision import RunningMode as VisionRunningMode
from mediapipe.tasks.python.core.base_options import BaseOptions

# 1. 配置与路径
model_path = 'pose_landmarker_heavy.task'
video_path = 'Ettla060322.mp4'

if not os.path.exists(video_path):
    print(f"❌ 找不到视频文件！")
    exit()

# 准备 CSV 表头 (包含 33 个点的 x,y,z)
csv_file = open('full_motion_data.csv', mode='w', newline='')
csv_writer = csv.writer(csv_file)
header = ['timestamp_ms']
for i in range(33):
    header.extend([f'pt{i}_x', f'pt{i}_y', f'pt{i}_z'])
csv_writer.writerow(header)

# 定义骨骼连接对 (肩膀、手臂、躯干、腿等)
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), # 上肢
    (11, 23), (12, 24), (23, 24),                     # 躯干
    (23, 25), (24, 26), (25, 27), (26, 28)            # 下肢
]

# 2. 配置 AI
options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO
)

try:
    with PoseLandmarker.create_from_options(options) as landmarker:
        cap = cv2.VideoCapture(video_path)
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success: break

            h, w, _ = frame.shape
            # 创建一个同步的黑色画布
            skeleton_screen = np.zeros((h, w, 3), dtype=np.uint8)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            if timestamp_ms == 0: timestamp_ms = 1

            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result and result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                
                # 保存所有 33 个点的数据
                row_data = [timestamp_ms]#create a row
                for lm in landmarks:
                    row_data.extend([lm.x, lm.y, lm.z])
                csv_writer.writerow(row_data)

                # 在黑色画布上画点和线
                # 1. 画线 (连接关节)
                for start_idx, end_idx in POSE_CONNECTIONS:
                    start_point = (int(landmarks[start_idx].x * w), int(landmarks[start_idx].y * h))
                    end_point = (int(landmarks[end_idx].x * w), int(landmarks[end_idx].y * h))
                    cv2.line(skeleton_screen, start_point, end_point, (0, 255, 0), 2) # 绿色的线

                # 2. 画点 (关节位置)
                for lm in landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(skeleton_screen, (cx, cy), 4, (0, 0, 255), -1) # 红色的点

            # 同步显示两个窗口
            cv2.imshow('Original Video', frame)
            cv2.imshow('Skeleton Track (Only Joints)', skeleton_screen)
            
            if cv2.waitKey(1) & 0xFF == 27: break

        cap.release()
        cv2.destroyAllWindows()
        csv_file.close()
        print("📁 全关节数据已保存，双窗口展示结束。")

except Exception as e:
    print(f"错误: {e}")
    csv_file.close()