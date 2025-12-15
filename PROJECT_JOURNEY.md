# 项目记录与概述

在完成了基于 **MediaPipe + 随机森林的传统机器学习** 方案后，虽然模型在标准姿态下表现良好，但存在明显的局限性：只适用于简单手势，复杂手势对旋转角度敏感导致结果不好。

为了探索更具**鲁棒性 (Robustness)** 的解决方案，本项目进入第二阶段：基于**卷积神经网络(CNN)** 的端到端识别。这次直接使用图像进行学习。

## 具体过程记录

### 初步数据准备与处理

为了进行对比实验，首先保留了上一阶段录制的六个基础手势视频（✋palm 、🤟love_you 、✊fist 、👉finger_gun 、👌ok 、✌️peace）。

再次基础上，补拍 nothing（负样本）数据集。在深度学习中，如果画面中没有手或者手在做无关动作，模型必须有一个“垃圾桶”类别来归纳这些情况，否则它会强行将其分类为某个特定手势（例如把空背景识别为 Peace），造成误报。

nothing 负样本包含了自然放松的手、做些日常小动作的手以及一些与正样本手势相似但不合规的手势动作等等。

<img src="./images/初步数据准备与处理1.jpg" alt="nothing初始拍摄结果" width="35%">

[`1_create_image_dataset.py`](./scripts/1_create_image_dataset.py) 的核心逻辑从“提取坐标”变为了“裁剪图像”。需要裁剪成正方形才能投喂模型，为了防止正方形 resize 导致手势变形（如拉长、压扁），引入了 Letterbox（黑边填充）逻辑：

``` py
def get_square_bbox(landmarks, img_w, img_h):
    ...
    # 动态外扩 (Padding)，取长边作为基准
    max_side = max(w, h)
    padding = max_side * EXPAND_RATIO
    # 生成正方形框
    box_size = max_side + (2 * padding)
    return x1, y1, x2, y2

def crop_and_pad(frame, x1, y1, x2, y2):
    ...
    crop = frame[valid_y1:valid_y2, valid_x1:valid_x2]
    # 补黑边，把有效部分还原成正方形，防止变形
    padded_img = cv2.copyMakeBorder(
        crop, pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT, value=[0, 0, 0]
    )
    return padded_img
```

还是隔五帧提取，放进不同标记的文件夹中，划分好数据集。

### 训练环境部署与硬件适配

用 cpu 训练有点缓慢，加上我的游戏本具有 “NVIDIA GeForce RTX 5070 Laptop GPU ”显卡，不用可惜。但是直接训练的过程中遭遇一个严重的硬件环境适配挑战，使用常规命令安装 PyTorch 后，运行训练脚本会直接报错。

经过排查，RTX 50 系列显卡采用最新的 Blackwell 架构（算力 sm_120），而 PyTorch Stable（稳定版）尚未支持。必须卸载旧版本，安装 PyTorch Nightly (Preview) 版本，才能成功调用 GPU。

解决环境问题后，在 [`2_train_cnn.py`](./scripts/2_train_cnn.py) 中，我们使用了 ResNet18 预训练模型，并加入了数据增强以对抗过拟合：

``` py
def get_data_transforms():
    """定义数据增强 (在线增强策略)"""
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        # 核心增强：旋转、翻转、变色、平移
        transforms.RandomRotation(30),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ...
    ])
    return train_transforms, val_transforms
# 加载 ResNet18 模型 (使用新版 API)
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(num_ftrs, len(class_names))
model = model.to(DEVICE)
```

### 第一次训练与“聪明汉斯”效应

<img src="./images/第一次训练与“聪明汉斯”效应1.jpg" alt="第一次训练结果" width="20%">  <img src="./images/第一次训练与“聪明汉斯”效应2.jpg" alt="第一次训练结果" width="20%">

如上图所示，采集了充足的数据。

下图展示了 15 轮的训练结果折线图。由于一开始设置的学习率 (Learning Rate) 为0.0005可能过大了，导致结果出现几次断崖下降，重新降低学习率为0.0001，同时增加了批次大小 (Batch Size) ，充分发挥显卡优势。

<img src="./images/第一次训练与“聪明汉斯”效应3.jpg" alt="第一次训练曲线1" width="49%">  <img src="./images/第一次训练与“聪明汉斯”效应4.jpg" alt="第一次训练曲线2" width="49%">

训练过程非常顺利，验证集准确率（Validation Accuracy）在第一轮就飙升到了 100%。

但是，在进行实时摄像头检测时，结果极差：无论什么手势都是👌ok 或者 nothing ，或者unsure。展示图片如下。

<img src="./images/第一次训练与“聪明汉斯”效应5.png" alt="第一次实时检测结果" height="182" width="260">  <img src="./images/第一次训练与“聪明汉斯”效应6.png" alt="第一次实时检测结果" height="182" width="240">  <img src="./images/第一次训练与“聪明汉斯”效应7.png" alt="第一次实时检测结果" height="182" width="235">  
<img src="./images/第一次训练与“聪明汉斯”效应8.png" alt="第一次实时检测结果" height="182" width="230">  <img src="./images/第一次训练与“聪明汉斯”效应9.png" alt="第一次实时检测结果" height="182" width="230">  <img src="./images/第一次训练与“聪明汉斯”效应10.png" alt="第一次实时检测结果" height="182" width="230">
<img src="./images/第一次训练与“聪明汉斯”效应11.png" alt="第一次实时检测结果" height="182" width="230">  <img src="./images/第一次训练与“聪明汉斯”效应12.png" alt="第一次实时检测结果" height="182" width="230">  <img src="./images/第一次训练与“聪明汉斯”效应13.png" alt="第一次实时检测结果" height="182" width="230">  <img src="./images/第一次训练与“聪明汉斯”效应14.png" alt="第一次实时检测结果" height="182" width="230">  <img src="./images/第一次训练与“聪明汉斯”效应15.png" alt="第一次实时检测结果" height="182" width="230">

原因分析：

- 模型学会了作弊 (Shortcut Learning) 。所采用的素材来自上个阶段的素材，除了👌ok 具有复杂的背景（统一了角度拍摄甚至露脸），其它手势的背景都较为单一，而 nothing 拍摄的时候也有相当多的书桌复杂背景。当实时摄像头打开时，我的背后有较为复杂的背景，模型大概率通过此进行了捷径学习。
- 样本由于是从视频隔几帧提取的，连着的照片很多其实较为相似，静态训练的结果虚高。

通过查找了很多资料弄清楚原因后，我也尝试寻找合适的拍摄方法。

github上有些 [`项目`](https://github.com/SparshaSaha/Hand-Gesture-Recognition-Using-Background-Elllimination-and-Convolution-Neural-Network/) 将手势进行黑白化处理，扣除了背景的影响，从而凸显出手部的训练。虽然能有效处理背景问题。

<img src="./images/第一次训练与“聪明汉斯”效应16.png" alt="github上的黑白处理方法" width="12%">  <img src="./images/第一次训练与“聪明汉斯”效应17.png" alt="github上的黑白处理方法" width="12%">  <img src="./images/第一次训练与“聪明汉斯”效应18.png" alt="github上的黑白处理方法" width="12%">  

但是这也算是一种特征提取，跟我们上个框架 “MediaPipe + 随机森林的传统机器学习” 底层逻辑一样，利用特征提取消除掉背景的复杂，从而更好地投喂机器进行学习。为了对比两种框架，最终我还是决定尝试最常见的负样本对抗方法，重拍所有数据集。

### 数据重拍与二次实验

这次我独立拍摄了所有数据集，核心目标是提高数据的背景多样性。

每个正样本手势：

- 单一背景，白墙、黑布、蓝窗帘等
- 复杂背景，混乱书桌、地板瓷砖、混乱地面、混乱寝室
- 我的衣服，含两三套我常穿的、后面检测可能还穿的衣服
- 明亮、阴暗下不同亮度的场景
- 每个场景可能手位于屏幕的中间或边缘，目的是都有一些因为边缘造成提取黑边的图像
- 多个不同旋转角度
- 不露脸拍摄（这个后面发现其实不太应该这样）

nothing 负样本在原先“自然放松的手、做些日常小动作的手以及一些与主手势相似但不合规的手势动作”的基础上，假动作增添：

- 更加混乱的、与正样本对应环境的素材
- 露脸的假动作
- 边缘黑边的素材

手动剔除了一些不好的数据，这次的数据也翻了一半。

<img src="./images/数据重拍与二次实验1.png" alt="第二次训练结果" width="17%">  <img src="./images/数据重拍与二次实验2.png" alt="第二次训练结果" width="17%">

重新训练曲线如下。

<img src="./images/数据重拍与二次实验3.png" alt="第二次训练曲线" width="50%">

努力重拍了所有数据集，但是实时检测结果依然不理想。这次基本还是不管什么手势正样本结果都只有一种。

### 转向 Web 端静态检测

努力尝试各种检测角度和摆放位置无果后，决定尝试 Web 端静态检测的方法找找问题，同时发现了较好的结果和原因的启发。

将原来的实时检测代码换成了 [`3_web_demo.py`](./scripts/3_web_demo.py) ,进行 web 端的检测。发现上传数据集里的静态照片以及自己拍摄的静态照片结果很好，基本能准确识别出，并且之前传统框架难以处理的 👌ok 在各个角度的结果都较好，克服了上个框架下的关键不足！

同时增添了拍摄单张照片的处理，用的是与实时检测相同的摄像头和环境布局，从而发现了实时检测的不足。

首先是 ✋ palm 、✌️ peace 、🤟 love_you ，这几个手势结果还不错，尝试的脸部环境、寝室环境、衣服环境都有不错的得分，说明这几个手势的数据采集及训练其实是过关的。可能由于实时检测的干扰变量太多（光照、模糊、对焦），掩盖了模型本身的性能，从而来不及在实时检测中得到较好的反馈。

<img src="./images/转向Web端静态检测1.png" alt="web拍摄检测palm" width="65%">  
<img src="./images/转向Web端静态检测2.png" alt="web拍摄检测palm" width="65%">
<img src="./images/转向Web端静态检测3.png" alt="web拍摄检测palm" width="65%">  
<img src="./images/转向Web端静态检测4.png" alt="web拍摄检测pece" width="65%">
<img src="./images/转向Web端静态检测5.png" alt="web拍摄检测pece" width="65%">

👉 finger_gun 、✊ fist 、👌ok受环境影响大，比如👉 finger_gun 脸部环境很明显没采集好，如果是衣服环境就能识别出来。✊ fist 太远容易识别不出手，也需要环境的调整。👌ok 也对角度有了明显的抗性，不足的是环境的问题。

<img src="./images/转向Web端静态检测6.png" alt="web拍摄检测finger_gun" width="65%">
<img src="./images/转向Web端静态检测7.png" alt="web拍摄检测finger_gun" width="65%">
<img src="./images/转向Web端静态检测8.png" alt="web拍摄检测finger_gun" width="65%">
<img src="./images/转向Web端静态检测8.png" alt="web拍摄检测finger_gun" width="65%">
<img src="./images/转向Web端静态检测9.png" alt="web拍摄检测fist" width="65%">
<img src="./images/转向Web端静态检测10.png" alt="web拍摄检测fist" width="65%">
<img src="./images/转向Web端静态检测11.png" alt="web拍摄检测ok" width="65%">
<img src="./images/转向Web端静态检测12.png" alt="web拍摄检测ok" width="65%">
<img src="./images/转向Web端静态检测13.png" alt="web拍摄检测ok" width="65%">
<img src="./images/转向Web端静态检测14.png" alt="web拍摄检测ok" width="65%">

我觉得这可能并不适合进行实时检测，所以最终以 Web 端进行代替。综合来看，上传简单、干净背景的手势图片将会有不错的得分和泛化能力，在线拍摄的话仍有背景环境的干扰，因为是采集我的数据所以不太具有泛化能力。

## 相关思考

总体来说，这部分框架下的实践虽不太完美，但也成功展示出了该框架的特点。

反反复复拍摄数据的过程让我深刻认识到了数据为王。相关正负样本的对抗背后说明了模型只会学习最容易的特征，很有可能通过背景环境进行“作弊”，这也是本项目仍有不足的地方。

与上个框架对比确实可以发现不同之处。**特征提取 + 机器学习** 确实能无视环境，但是对于角度的识别就不好。**深度学习** 的难点在于数据的采集，如何平衡正负样本真的很让人头疼，但各种变形和大幅度旋转更加符合现实。

虽然最终没有实现完美的实时通用检测，但 Web Demo 成功证明了 CNN 在提取高维几何特征上的优势。目前的局限性主要源于数据集的偏差。未来的改进方向是在不断积累经验后，严格设计好所有环境的各种样本数量，团队化标准地采集所需的数据。
