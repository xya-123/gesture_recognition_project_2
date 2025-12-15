# scripts/1_create_image_dataset.py
import cv2
import mediapipe as mp
import os
import shutil
import random
import numpy as np

# ================= 配置区域 =================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
RAW_VIDEOS_PATH = os.path.join(PROJECT_ROOT, "data", "raw_videos")
OUTPUT_DATASET_PATH = os.path.join(PROJECT_ROOT, "data", "processed_images")

IMG_SIZE = 224
FRAME_INTERVAL = 5
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15

# 【改进点1】动态扩充比例：手越大，周围留白越多
EXPAND_RATIO = 0.2  # 在手部边界基础上外扩 20%
# ===========================================


def create_dir_structure(classes):
    """创建并清空数据集目录"""
    if os.path.exists(OUTPUT_DATASET_PATH):
        print(f"🧹 清理旧数据: {OUTPUT_DATASET_PATH}...")
        shutil.rmtree(OUTPUT_DATASET_PATH)

    splits = ['train', 'val', 'test']
    for split in splits:
        for cls in classes:
            os.makedirs(os.path.join(OUTPUT_DATASET_PATH,
                        split, cls), exist_ok=True)


def get_square_bbox(landmarks, img_w, img_h):
    """
    计算正方形裁剪框
    解决问题：防止变形，防止切手
    """
    # 1. 找到原本紧凑的边界
    x_coords = [lm.x * img_w for lm in landmarks.landmark]
    y_coords = [lm.y * img_h for lm in landmarks.landmark]
    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)

    # 2. 计算手部的宽和高
    w = x_max - x_min
    h = y_max - y_min

    # 3. 动态外扩 (Padding)
    # 取长边作为基准，确保手部转动时也能包住
    max_side = max(w, h)
    padding = max_side * EXPAND_RATIO

    # 计算新的中心点
    cx = (x_min + x_max) / 2
    cy = (y_min + y_max) / 2

    # 4. 生成正方形框 (边长 = 长边 + 2倍Padding)
    # 这样手势怎么转都在框里，且框是正方形，缩放不会变形
    box_size = max_side + (2 * padding)

    x1 = int(cx - box_size / 2)
    y1 = int(cy - box_size / 2)
    x2 = int(cx + box_size / 2)
    y2 = int(cy + box_size / 2)

    return x1, y1, x2, y2


def crop_and_pad(frame, x1, y1, x2, y2):
    """
    安全裁剪并补黑边 (Letterbox)
    解决问题：如果框画出屏幕外了，用黑色填充，而不是报错或强行拉伸
    """
    h, w = frame.shape[:2]

    # 这一步很关键：处理边界溢出
    # 如果 x1 < 0，说明框在屏幕左边外面，我们需要在裁剪后的图左边补黑边
    pad_left = abs(min(0, x1))
    pad_top = abs(min(0, y1))
    pad_right = max(0, x2 - w)
    pad_bottom = max(0, y2 - h)

    # 实际在屏幕内的有效坐标
    valid_x1 = max(0, x1)
    valid_y1 = max(0, y1)
    valid_x2 = min(w, x2)
    valid_y2 = min(h, y2)

    # 裁剪屏幕内的部分
    if valid_x2 <= valid_x1 or valid_y2 <= valid_y1:
        return None  # 无效裁剪

    crop = frame[valid_y1:valid_y2, valid_x1:valid_x2]

    # 补黑边，把有效部分还原成正方形
    # cv2.BORDER_CONSTANT 表示用纯色填充 (默认黑色 0,0,0)
    padded_img = cv2.copyMakeBorder(
        crop,
        pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT,
        value=[0, 0, 0]
    )

    return padded_img


def process_all_videos():
    if not os.path.exists(RAW_VIDEOS_PATH):
        print("❌ 错误：找不到 data/raw_videos 文件夹！")
        return

    # 排除隐藏文件
    classes = [d for d in os.listdir(RAW_VIDEOS_PATH)
               if os.path.isdir(os.path.join(RAW_VIDEOS_PATH, d)) and not d.startswith('.')]

    print(f"🎯 目标类别: {classes}")
    create_dir_structure(classes)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=False,
                           max_num_hands=1, min_detection_confidence=0.5)

    # 【新增】统计字典
    stats = {cls: 0 for cls in classes}
    total_images = 0

    for gesture_name in classes:
        gesture_dir = os.path.join(RAW_VIDEOS_PATH, gesture_name)

        # 递归找视频
        video_files = []
        for root, dirs, files in os.walk(gesture_dir):
            for file in files:
                if file.lower().endswith(('.mp4', '.mov', '.avi')):
                    video_files.append(os.path.join(root, file))

        print(f"\n🎥 处理 {gesture_name}: 共 {len(video_files)} 个视频")

        for video_path in video_files:
            cap = cv2.VideoCapture(video_path)
            frame_count = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                if frame_count % FRAME_INTERVAL != 0:
                    continue

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(frame_rgb)

                if results.multi_hand_landmarks:
                    h, w, c = frame.shape
                    # 1. 计算正方形框 (带动态Padding)
                    x1, y1, x2, y2 = get_square_bbox(
                        results.multi_hand_landmarks[0], w, h)

                    # 2. 裁剪并补黑边 (防止变形)
                    final_img = crop_and_pad(frame, x1, y1, x2, y2)

                    if final_img is not None:
                        try:
                            # 3. 缩放到 224x224 (此时已经是正方形，resize不会变形)
                            resized_img = cv2.resize(
                                final_img, (IMG_SIZE, IMG_SIZE))

                            # 数据集划分
                            rand = random.random()
                            if rand < TRAIN_RATIO:
                                split = 'train'
                            elif rand < (TRAIN_RATIO + VAL_RATIO):
                                split = 'val'
                            else:
                                split = 'test'

                            base_name = os.path.splitext(
                                os.path.basename(video_path))[0]
                            file_name = f"{gesture_name}_{base_name}_{frame_count}.jpg"
                            save_path = os.path.join(
                                OUTPUT_DATASET_PATH, split, gesture_name, file_name)

                            cv2.imwrite(save_path, resized_img)
                            stats[gesture_name] += 1
                            total_images += 1

                        except Exception as e:
                            print(f"⚠️ 图片保存失败: {e}")

            cap.release()

    print("\n" + "="*50)
    print("✅ 数据集制作完成！")
    print(f"📂 输出目录: {OUTPUT_DATASET_PATH}")
    print("-" * 30)
    print("📊 各类别样本数量统计:")
    for cls, count in stats.items():
        print(f"   - {cls}: {count} 张")
    print(f"   ----------------")
    print(f"   总计: {total_images} 张")
    print("="*50)


if __name__ == "__main__":
    process_all_videos()
