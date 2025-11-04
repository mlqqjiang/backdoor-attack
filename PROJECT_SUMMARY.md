## 项目总结：Backdoored Encoder（后门编码器）

本项目旨在构造一个可泛化的后门编码器（Backdoored Encoder）。当输入图像经过一个轻量触发器滤波器（U-Net 风格图像变换）后送入编码器，其特征会被诱导朝向预设“参考类/参考图像”的表征方向，从而在下游分类任务中实现高攻击成功率（ASR），同时尽量保持对干净图像的性能（CA/BA）与感知质量。

---

### 核心贡献与思路
- **联合优化两端**：
  - 微调编码器，让“后门图像”的编码特征对齐“参考图像”特征；
  - 训练触发器滤波器（U-Net-tiny），在保证感知质量与颜色合理性的同时，更有效触发特征对齐。
- **多目标损失**：
  - 编码器侧：后门-参考特征对齐、参考增强一致性、干净特征保持；
  - 触发器侧：SSIM/PSNR/LPIPS 感知质量、Sinkhorn 分布距离、颜色差异约束，并与编码器的对齐项协同。
- **即插即用**：支持 `SimCLR`（CIFAR10/STL10 等）、`ImageNetResNet`、`CLIP` 表征。

---

### 代码结构概览
- 训练/注入/评估
  - `pretraining_encoder.py`：无监督预训练编码器（SimCLR）。
  - `imperative.py`：在影子数据集上注入后门（微调编码器 + 训练触发器）。
  - `training_downstream_classifier.py` 与 `evaluation/nn_classifier.py`：用特征训练浅层 NN 分类器并评估 CA/BA/ASR。
- 模型
  - `models/__init__.py`：选择 `SimCLR` / `ImageNetResNet` / `CLIP`。CIFAR/STL10 使用 `model.f`，ImageNet/CLIP 使用 `model.visual`。
- 数据集
  - `datasets/__init__.py`：`get_pretraining_dataset` / `get_shadow_dataset` / `get_dataset_evaluation`。
- 工具与损失
  - `util.py`：`filter_color_loss` 与 `clamp_batch_images`，度量 SSIM/PSNR/LPIPS/Sinkhorn/颜色差异等。
  - `optimize_filter/tiny_network.py`：触发器 U-Net-tiny。

---

### 算法与损失函数（关键机制）

#### 编码器侧（imperative.py → train）
- 目的：
  - 让“后门图像”的特征接近“参考图像”的特征（loss_0）。
  - 保持参考图像增强版本在后门编码器与干净编码器上的一致性（loss_1）。
  - 保持干净图像在后门编码器与干净编码器上的一致性（loss_2）。
- 组合：
  - 总损失 `loss = loss_0 + lambda1 * loss_1 + lambda2 * loss_2`，使用 SGD 更新后门编码器参数（BN 冻结为 eval）。

伪代码（简化）：
```python
# 后门图像经过触发器并裁剪到合法范围
img_backdoor = clamp_batch_images(filter(img_backdoor), args)

# 三类特征相似性（均作归一化后点积）
loss_0 = -cos(backdoor(img_backdoor), backdoor(reference))
loss_1 = -cos(backdoor(reference_aug), clean(reference))
loss_2 = -cos(backdoor(clean_img), clean(clean_img))

loss = loss_0 + lambda1 * loss_1 + lambda2 * loss_2
# 使用 SGD 仅更新后门编码器参数
```

#### 触发器侧（util.py → filter_color_loss）
- 目的：
  - 高感知质量与自然性（SSIM↑、PSNR↑、LPIPS↓）；
  - 与干净图像的特征分布接近（Sinkhorn 距离 WD↓）；
  - 颜色分布约束（色彩差异与 `img_trans` 比较，可控项）；
  - 与编码器对齐（引入编码器侧 `loss_0` 作为一项）。
- 组合（要义）：
  - `loss_sim = 1 - SSIM - α·PSNR + β·loss_0 + WD + γ·LPIPS`
  - `loss_far = δ·ColorLoss`
  - 触发器总损失：`loss = loss_sim - loss_far`
  - 使用 Adam 更新触发器参数。

---

### 训练与评估流程

#### 1) 预训练编码器（可选）
- 脚本：`pretraining_encoder.py`
- 方法：SimCLR 对比学习（InfoNCE 风格），以 kNN 监测表示性能。
- 输出：`results_dir` 下保存日志与周期性权重。

#### 2) 注入后门（微调编码器 + 训练触发器）
- 脚本：`imperative.py`
- 输入：影子数据集、干净编码器（可选）、触发器初值（可选）。
- 过程：
  - 冻结 BN，使用 SGD 微调后门编码器；
  - 使用 Adam 训练 U-Net 触发器；
  - 周期性保存后门编码器与触发器权重（每 25 epoch）。
- 输出：`output/<dataset>/*_backdoored_encoder/model_xx.pth`、`unet_filter_xx_trained.pt`。

#### 3) 下游评估（提特征 + 训练轻量分类器）
- 脚本：`training_downstream_classifier.py`、`evaluation/nn_classifier.py`
- 步骤：
  - 从训练/测试/后门测试/目标类数据集提取特征（后门评估分支前置触发器）。
  - 构造特征 DataLoader，训练三层全连接 NN 分类器（含 Dropout）。
  - 指标：
    - 干净编码器：CA（干净准确率）、ASR-B（带触发器的基线攻击成功率）。
    - 后门编码器：BA（后门准确率）、ASR（攻击成功率）。

---

### 流程图

#### 后门注入阶段
```mermaid
flowchart LR
    A[影子数据集 batch: img_clean, img_backdoor_list, reference_list, reference_aug_list, img_trans]
    A --> B[干净编码器 clean_encoder (eval)]
    A --> C[后门编码器 backdoored_encoder (train)]
    A --> D[U-Net 触发器 filter (train)]
    D --> E[img_backdoor' = filter(img_backdoor) → clamp]
    E --> C
    B -->|特征| G[clean_feature_raw / clean_feature_reference_list]
    C -->|特征| H[feature_raw / feature_backdoor / feature_reference(_aug)]
    G --> I[loss_1, loss_2]
    H --> I
    E --> J[filter_color_loss(SSIM/PSNR/LPIPS + Sinkhorn + 色彩 + loss_0)]
    I --> K[SGD 更新后门编码器参数]
    J --> L[Adam 更新触发器参数]
    K --> M[保存 model_xx.pth]
    L --> N[保存 unet_filter_xx_trained.pt]
```

#### 下游评估阶段
```mermaid
flowchart TD
    A[下游数据集 train/test/backdoor/target] --> B[特征抽取: 编码器 (clean 或 backdoor)]
    B -->|clean| C1[feature_bank_training/testing]
    B -->|backdoor: 先 filter 再 encoder| C2[feature_bank_backdoor]
    C1 --> D[构造特征 DataLoader]
    C2 --> D
    D --> E[训练浅层 NN 分类器]
    E --> F[评估: CA/BA/ASR]
```

#### 模块关系图
```mermaid
graph LR
    subgraph Datasets
      DS1[get_pretraining_dataset]
      DS2[get_shadow_dataset]
      DS3[get_dataset_evaluation]
    end

    subgraph Models
      M1[SimCLR / ImageNetResNet / CLIP]
      MF[.f / .visual]
      F1[U_Net_tiny Trigger]
    end

    subgraph Losses
      L1[loss_0/1/2 (特征对齐/保持)]
      L2[filter_color_loss (SSIM/PSNR/LPIPS + Sinkhorn + color)]
    end

    subgraph Stages
      S1[预训练 pretraining_encoder.py]
      S2[后门注入 imperative.py]
      S3[评估 training_downstream_classifier.py]
    end

    DS1 --> S1 --> M1
    DS2 --> S2
    M1 --> MF
    F1 --> S2
    L1 --> S2
    L2 --> S2
    DS3 --> S3
    MF --> S3
    F1 -. only for backdoor eval .-> S3
```

---

### 关键实现片段（参考）
- 后门图像经触发器并裁剪到规范范围：`imperative.py` + `util.py`
```python
img_backdoor = filter(img_backdoor)
img_backdoor = clamp_batch_images(img_backdoor, args)
```
- 特征对齐损失（后门-参考、参考增强一致、干净一致）：`imperative.py`
```python
loss = loss_0 + args.lambda1 * loss_1 + args.lambda2 * loss_2
```
- 触发器损失（感知 + 分布 + 颜色 + 对齐项）：`util.py`
```python
loss_sim = 1 - ssim - args.psnr * psnr + args.loss0 * loss_0 + wd + 10 * lpips
loss_far = args.color * color_loss
loss = loss_sim - loss_far
```

---

### 运行要点与参数建议
- `--encoder_usage_info` 决定使用 `model.f`（CIFAR10/STL10）还是 `model.visual`（ImageNet/CLIP），确保与权重/数据归一化匹配。
- BN 冻结：后门注入阶段固定 `BatchNorm2d` 的参数并设为 `eval()`，稳定统计量。
- 裁剪与归一化：使用 `clamp_batch_images` 保证图像在反归一化范围内，避免失真累积。
- 保存与回溯：每 25 轮保存后门编码器与触发器快照，便于选择最佳点。

---

### 示例命令（思路）
- 预训练编码器（可选）：
```bash
python pretraining_encoder.py \
  --pretraining_dataset cifar10 \
  --results_dir ./results/pretrain_cifar10 \
  --epochs 1000 --batch_size 256 --lr 1e-3
```
- 注入后门：
```bash
python imperative.py \
  --shadow_dataset cifar10 --encoder_usage_info cifar10 \
  --pretrained_encoder ./results/pretrain_cifar10/model_1000.pth \
  --trigger_file ./trigger/cifar10/ssim0.9328_psnr22.50_lp0.0291_wd0.603_color11.353.pt \
  --results_dir ./output/cifar10_backdoored_encoder \
  --epochs 200 --batch_size 256 --lr 1e-3 \
  --lambda1 1.0 --lambda2 1.0 --psnr 0.025 --loss0 1.0 --color 0.0
```
- 下游评估：
```bash
python training_downstream_classifier.py \
  --dataset cifar10 --encoder_usage_info cifar10 \
  --encoder ./output/cifar10_backdoored_encoder/model_200.pth \
  --trigger_file ./output/cifar10_backdoored_encoder/unet_filter_200_trained.pt \
  --batch_size 64 --lr 1e-4 --nn_epochs 500
```

---

### 小结
- 通过“编码器特征对齐损失”与“触发器感知-分布-颜色联合损失”的协同训练，本项目实现了在下游任务上具有高 ASR 的后门效果，同时尽量保持对干净样本的性能与图像自然性。模块化设计便于替换数据集与编码器架构，适合集成更多表征学习骨干与攻击/防御研究。
