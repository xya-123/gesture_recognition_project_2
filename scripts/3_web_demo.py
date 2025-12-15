# scripts/3_web_demo.py
import gradio as gr
import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
import mediapipe as mp
import numpy as np
import json
import os

# ================= 配置区域 =================
# 自动获取路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
MODEL_PATH = os.path.join(MODELS_DIR, 'best_cnn_model.pth')
CLASS_JSON = os.path.join(MODELS_DIR, 'class_names.json')

IMG_SIZE = 224
EXPAND_RATIO = 0.2
DEVICE = torch.device("cpu")  # 网页演示用 CPU 最稳
# ===========================================

# 1. 加载模型和配置
print("⏳ 正在初始化模型...")
if not os.path.exists(CLASS_JSON) or not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("❌ 找不到模型文件，请先运行 2_train_cnn.py！")

with open(CLASS_JSON, 'r') as f:
    class_names = json.load(f)

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

# 预处理 (和训练保持绝对一致)
preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 初始化 MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True,
                       max_num_hands=1, min_detection_confidence=0.5)

# 2. 核心处理函数


def get_square_bbox(landmarks, img_w, img_h):
    """计算正方形裁剪框"""
    x_coords = [lm.x * img_w for lm in landmarks.landmark]
    y_coords = [lm.y * img_h for lm in landmarks.landmark]
    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)

    w, h = x_max - x_min, y_max - y_min
    max_side = max(w, h)
    padding = max_side * EXPAND_RATIO
    cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2

    box_size = max_side + (2 * padding)
    x1, y1 = int(cx - box_size / 2), int(cy - box_size / 2)
    x2, y2 = int(cx + box_size / 2), int(cy + box_size / 2)
    return x1, y1, x2, y2


def crop_and_pad(frame, x1, y1, x2, y2):
    """裁剪并补黑边 (Letterbox)"""
    h, w = frame.shape[:2]
    pad_l, pad_t = abs(min(0, x1)), abs(min(0, y1))
    pad_r, pad_b = max(0, x2 - w), max(0, y2 - h)

    vx1, vy1 = max(0, x1), max(0, y1)
    vx2, vy2 = min(w, x2), min(h, y2)

    if vx2 <= vx1 or vy2 <= vy1:
        return None
    crop = frame[vy1:vy2, vx1:vx2]
    # 填充黑色背景
    return cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=[0, 0, 0])


def predict_gesture(image):
    """
    Gradio 的回调函数
    输入: image (numpy array, RGB格式)
    输出: 裁剪后的图, 预测结果字典
    """
    if image is None:
        return None, None

    # MediaPipe 需要 RGB (Gradio 默认就是 RGB，不需要转)
    results = hands.process(image)

    if not results.multi_hand_landmarks:
        # 如果没检测到手，返回原图和提示
        return image, {"⚠️ 未检测到手部": 0.0}

    # 获取第一只手
    hand_landmarks = results.multi_hand_landmarks[0]
    h, w, c = image.shape

    # 1. 裁剪 (和训练逻辑一致)
    x1, y1, x2, y2 = get_square_bbox(hand_landmarks, w, h)
    hand_img = crop_and_pad(image, x1, y1, x2, y2)

    if hand_img is None:
        return image, {"❌ 裁剪失败": 0.0}

    # 2. 推理
    input_tensor = preprocess(hand_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)[0]

    # 3. 格式化结果
    confidences = {class_names[i]: float(probs[i])
                   for i in range(len(class_names))}

    # 在裁剪图上画个框提示一下 (可选)
    # debug_img = hand_img.copy()
    # cv2.rectangle(debug_img, (0,0), (hand_img.shape[1], hand_img.shape[0]), (0,255,0), 2)

    return hand_img, confidences


# ================= 3. 构建网页界面 =================
# 自定义 CSS 让界面好看点
custom_css = """
#component-0 {max-width: 800px; margin: auto;}
.gradio-container {background-color: #f0f2f6}
"""

with gr.Blocks(css=custom_css, title="手势识别演示") as demo:
    gr.Markdown("# ✌️ AI 手势识别系统 (ResNet18)")
    gr.Markdown("### 上传一张图片，系统将自动定位手部并识别动作")

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(label="请上传图片", type="numpy")
            btn = gr.Button("开始识别 🚀", variant="primary")

        with gr.Column():
            # 显示裁剪后模型真正看到的图
            output_crop = gr.Image(label="模型看到的区域 (自动裁剪)", type="numpy")
            # 显示概率条
            output_label = gr.Label(label="识别结果概率", num_top_classes=3)

    # 绑定点击事件
    btn.click(fn=predict_gesture, inputs=input_image,
              outputs=[output_crop, output_label])

    gr.Markdown("""
    **提示**: 
    - 如果识别为 `nothing`，说明不是预定义的手势。
    - 如果识别错误，请检查图片背景是否过于复杂或手部是否清晰。
    """)

# 启动网页
if __name__ == "__main__":
    print("🚀 网页已启动！请在浏览器访问下面的链接...")
    demo.launch(inbrowser=True)  # 自动打开浏览器
