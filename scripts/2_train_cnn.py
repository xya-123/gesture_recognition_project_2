# scripts/2_train_cnn.py
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
import os
import time
import json

# 尝试导入绘图库
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# ================= 配置区域 =================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATASET_PATH = os.path.join(PROJECT_ROOT, "data", "processed_images")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

BATCH_SIZE = 64          # RTX 5070 显存充足，跑 32 没问题
LEARNING_RATE = 0.0001
NUM_EPOCHS = 15

# 标准设备检测
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ===========================================


def get_data_transforms():
    """定义数据增强 (在线增强策略)"""
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        # 核心增强：旋转、翻转、变色、平移
        transforms.RandomRotation(30),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    return train_transforms, val_transforms


def train_model():
    print("=" * 50)
    print(f"🚀 启动训练程序 (ResNet18)")

    # 输出设备信息
    if DEVICE.type == 'cuda':
        print(f"✅ 使用设备: GPU ({torch.cuda.get_device_name(0)})")
        print(f"   PyTorch版本: {torch.__version__}")
    else:
        print("⚠️ 使用设备: CPU (未检测到显卡，请检查驱动)")
    print("=" * 50)

    train_trans, val_trans = get_data_transforms()

    # 1. 加载数据
    if not os.path.exists(os.path.join(DATASET_PATH, 'train')):
        print(f"❌ 错误: 找不到数据集目录 {DATASET_PATH}")
        return

    train_dataset = datasets.ImageFolder(os.path.join(
        DATASET_PATH, 'train'), transform=train_trans)
    val_dataset = datasets.ImageFolder(os.path.join(
        DATASET_PATH, 'val'), transform=val_trans)
    class_names = train_dataset.classes

    # num_workers=4 可以利用多核 CPU 加速数据读取 (如果报错改为 0)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    print(
        f"📂 数据加载成功 | 类别: {len(class_names)} | 训练集: {len(train_dataset)} | 验证集: {len(val_dataset)}")

    # 2. 加载模型 (使用新版 API)
    print("🧠 加载 ResNet18 模型...")
    # 使用新版权重枚举，更规范
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # 修改全连接层适配我们的分类数
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(class_names))

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {'train_acc': [], 'val_acc': [], 'train_loss': []}
    best_acc = 0.0
    start_time = time.time()

    # 3. 训练循环
    for epoch in range(NUM_EPOCHS):
        print(f'\nEpoch {epoch+1}/{NUM_EPOCHS}')
        print('-' * 10)

        # --- 训练 ---
        model.train()
        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = running_corrects.double() / len(train_dataset)
        history['train_loss'].append(epoch_loss)
        history['train_acc'].append(epoch_acc.item())

        print(f'Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

        # --- 验证 ---
        model.eval()
        val_running_corrects = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                val_running_corrects += torch.sum(preds == labels.data)

        val_acc = val_running_corrects.double() / len(val_dataset)
        history['val_acc'].append(val_acc.item())

        print(f'Val Acc: {val_acc:.4f}')

        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            os.makedirs(MODELS_DIR, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(
                MODELS_DIR, 'best_cnn_model.pth'))
            with open(os.path.join(MODELS_DIR, 'class_names.json'), 'w') as f:
                json.dump(class_names, f)
            print("🌟 New Best Model Saved!")

    time_elapsed = time.time() - start_time
    print(f'\n✅ 训练完成! 总耗时: {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'🏆 最佳准确率: {best_acc:.4f}')

    # 绘图
    if HAS_MATPLOTLIB:
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.plot(history['train_acc'], label='Train')
        plt.plot(history['val_acc'], label='Validation')
        plt.title('Accuracy')
        plt.legend()
        plt.subplot(1, 2, 2)
        plt.plot(history['train_loss'], label='Loss')
        plt.title('Loss')
        plt.savefig(os.path.join(MODELS_DIR, 'training_history.png'))
        print("📊 训练曲线图已保存")


if __name__ == "__main__":
    train_model()
