##########################train.py#####################################
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import datasets, transforms
import os
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# 1. 定义模型
# #无复用
# class NumberNet(nn.Module):
#     def __init__(self, num_classes=256):
#         super(NumberNet, self).__init__()
#         self.features = nn.Sequential(
#             # 输入: 3x16x16 (如果是转灰度则为1x16x16)
#             nn.Conv2d(3, 32, kernel_size=3, padding=1),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(kernel_size=2), # 输出: 32x8x8

#             nn.Conv2d(32, 64, kernel_size=3, padding=1),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(kernel_size=2), # 输出: 64x4x4

#             nn.Conv2d(64, 128, kernel_size=3, padding=1),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(kernel_size=2), # 输出: 128x2x2
#         )
#         self.classifier = nn.Sequential(
#             nn.Dropout(0.4),
#             nn.Linear(128 * 2 * 2, 512),
#             nn.ReLU(inplace=True),
#             nn.Dropout(0.4),
#             nn.Linear(512, num_classes)
#         )

#     def forward(self, x):
#         x = self.features(x)
#         x = torch.flatten(x, 1)
#         x = self.classifier(x)
#         return x
#有复用
class NumberNet(nn.Module):
    def __init__(self, num_classes=256):
        super(NumberNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2), # 输出: 64x16x16
            nn.Dropout(0.5),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2), # 输出: 64x8x8
            nn.Dropout(0.5),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 8 * 8, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

def train_model():
    # 2. 定义数据转换
    # 注意：ToTensor() 会将 PIL Image 转换为 [C, H, W] 且范围在[0,1]的Tensor
    data_transforms = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((32,32)),
        transforms.ToTensor(),
        # 可以添加数据增强，例如随机旋转、对比度调整等，使模型更鲁棒
        # transforms.RandomRotation(5),
        # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # 使用ImageNet的均值和标准差  【H，W，3]
        # transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # 3. 加载数据集 (假设使用文件夹结构)
    data_dir = '/home/ss/Videos/NeRV-master/decode_datapageNet/dataset_复用/train_dataset打乱版'  # 替换为你的数据集路径
    dataset = datasets.ImageFolder(root=data_dir, transform=data_transforms)

    # 划分训练集和验证集
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    # 创建数据加载器
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    # 4. 设置设备、模型、损失函数和优化器
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = NumberNet(num_classes=256).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    # 5. 训练参数与数据记录（用于绘图）
    num_epochs = 100  # 总训练轮次
    # 初始化列表存储每轮的训练/验证指标
    train_loss_history = []    # 训练损失
    val_loss_history = []      # 验证损失
    train_acc_history = []     # 训练准确率
    val_acc_history = []

    # 6. 核心训练循环
    for epoch in range(num_epochs):
        # -------------------------- 训练阶段 --------------------------
        model.train()  # 切换为训练模式（启用Dropout、BatchNorm更新）
        train_running_loss = 0.0  # 累计训练损失
        train_correct = 0         # 累计训练正确预测数
        train_total = 0           # 累计训练样本数

        for inputs, labels in train_loader:
            # 数据加载到设备（GPU/CPU）
            inputs = inputs.to(device)
            labels = labels.to(device)

            # 前向传播 + 计算损失
            optimizer.zero_grad()  # 清空梯度（避免累计）
            outputs = model(inputs)  # 模型预测输出
            loss = criterion(outputs, labels)  # 计算损失

            # 反向传播 + 参数更新
            loss.backward()  # 计算梯度
            optimizer.step()  # 更新模型参数

            # 统计训练指标
            train_running_loss += loss.item() * inputs.size(0)  # 损失累计（乘以batch_size）
            _, predicted = torch.max(outputs.data, 1)  # 获取预测类别（概率最大的类别）
            train_total += labels.size(0)              # 累计样本数
            train_correct += (predicted == labels).sum().item()  # 累计正确数

        # 计算当前轮训练的平均损失和准确率
        train_epoch_loss = train_running_loss / train_total
        train_epoch_acc = train_correct / train_total
        # 记录到历史列表
        train_loss_history.append(train_epoch_loss)
        train_acc_history.append(train_epoch_acc)

        # -------------------------- 验证阶段 --------------------------
        model.eval()  # 切换为评估模式（禁用Dropout、固定BatchNorm）
        val_running_loss = 0.0    # 累计验证损失
        val_correct = 0           # 累计验证正确预测数
        val_total = 0             # 累计验证样本数

        with torch.no_grad():  # 禁用梯度计算（节省内存，加速推理）
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                # 前向传播（无反向传播）
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                # 统计验证指标
                val_running_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        

        # 计算当前轮验证的平均损失和准确率
        val_epoch_loss = val_running_loss / val_total
        val_epoch_acc = val_correct / val_total
        # 记录到历史列表
        val_loss_history.append(val_epoch_loss)
        val_acc_history.append(val_epoch_acc)

        # -------------------------- 打印当前轮结果 --------------------------
        print(f"Epoch [{epoch+1:3d}/{num_epochs:3d}]")
        print(f"Train | Loss: {train_epoch_loss:.4f} | Acc: {train_epoch_acc:.4f}")
        print(f"Val   | Loss: {val_epoch_loss:.4f} | Acc: {val_epoch_acc:.4f}")
        print("-" * 60)

    # 7. 保存训练完成的模型
    model_save_path = '/home/ss/Videos/NeRV-master/decode_datapageNet/number_classifier.pth'
    torch.save(model.state_dict(), model_save_path)
    print(f"\nTraining completed! Model saved to: {model_save_path}")

    # 8. 绘制训练/验证曲线（损失 + 准确率）
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']  # 适配英文显示（中文可改为'WenQuanYi Zen Hei'）
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))  # 1行2列子图（损失图 + 准确率图）

    # -------------------------- 子图1：损失曲线 --------------------------
    ax1.plot(range(1, num_epochs+1), train_loss_history, 
             label='Train Loss', color='#1f77b4', linewidth=2)
    ax1.plot(range(1, num_epochs+1), val_loss_history, 
             label='Val Loss', color='#ff7f0e', linewidth=2, linestyle='--')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)  # 显示网格，便于观察趋势

    # -------------------------- 子图2：准确率曲线 --------------------------
    ax2.plot(range(1, num_epochs+1), train_acc_history, 
             label='Train Accuracy', color='#1f77b4', linewidth=2)
    ax2.plot(range(1, num_epochs+1), val_acc_history, 
             label='Val Accuracy', color='#ff7f0e', linewidth=2, linestyle='--')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Training & Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1.05)  # 固定准确率范围0-1.05，使曲线更直观

    # 调整子图间距，避免标签重叠
    plt.tight_layout()

    # 保存曲线图片（高分辨率，300dpi）
    curve_save_path = '/home/ss/Videos/NeRV-master/decode_datapageNet/train_validation_curves.png'
    plt.savefig(curve_save_path, dpi=300, bbox_inches='tight')
    print(f"Training curves saved to: {curve_save_path}")

    # 显示曲线（运行时自动弹出窗口）
    plt.show()

# 执行训练（仅当直接运行该脚本时触发）
if __name__ == '__main__':
    train_model()


#-------------------------------------------------------Top5加权分类-------------------------------------------------------------------#
# import torch, torch.nn as nn, torch.optim as optim
# from torch.utils.data import DataLoader, random_split
# from torchvision import datasets, transforms
# from torch.optim.lr_scheduler import ReduceLROnPlateau
# import copy, os, numpy as np
# import matplotlib.pyplot as plt

# # -------------------- 模型：Top-5 自学习权重加权网络 --------------------
# class Top5WeightedNet(nn.Module):
#     def __init__(self, num_classes=256):
#         super().__init__()
#         self.features = nn.Sequential(
#             nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(inplace=True),
#             nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True),
#             nn.MaxPool2d(2), nn.Dropout(0.5),
#             nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
#             nn.MaxPool2d(2), nn.Dropout(0.5),
#         )
#         self.classifier = nn.Sequential(
#             nn.Linear(64 * 8 * 8, 1024), nn.ReLU(inplace=True), nn.Dropout(0.7),
#             nn.Linear(1024, num_classes)
#         )
#         self.weight_head = nn.Sequential(
#             nn.Linear(64 * 8 * 8, 128), nn.ReLU(inplace=True),
#             nn.Linear(128, 5)
#         )

#     def forward(self, x, is_infer=False):
#         feat = self.features(x)
#         flat_feat = torch.flatten(feat, 1)
#         logits = self.classifier(flat_feat)
#         probs = nn.functional.softmax(logits, dim=1)
#         raw_weights = self.weight_head(flat_feat)
#         norm_weights = nn.functional.softmax(raw_weights, dim=1)
#         top5_probs, top5_classes = torch.topk(probs, k=5, dim=1)

#         if is_infer:
#             weighted_pred = (top5_classes.float() * norm_weights).sum(dim=1)
#             return weighted_pred
#         else:
#             return top5_classes, norm_weights, logits

# # -------------------- 训练函数（新增准确率计算） --------------------
# def train_model(data_dir,
#                 batch_size=64,
#                 num_epochs=200,
#                 lr=1e-4,
#                 patience_lr=5,
#                 patience_es=15,
#                 weight_cls=0.5,
#                 weight_reg=0.5,
#                 acc_threshold=1.0,  # 加权预测准确率的误差阈值（可调整）
#                 model_path='number_top5_weighted_best.pth',
#                 curve_path='curve_top5_weighted.png'):
#     transform = transforms.Compose([
#         transforms.Grayscale(num_output_channels=1),
#         transforms.ToTensor(),
#         transforms.Normalize([0.5], [0.5])
#     ])
    
#     dataset = datasets.ImageFolder(data_dir, transform=transform)
#     train_size = int(0.8 * len(dataset))
#     val_size = len(dataset) - train_size
#     train_set, val_set = random_split(dataset, [train_size, val_size])
#     train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2)
#     val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=2)

#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     model = Top5WeightedNet().to(device)
#     criterion_cls = nn.CrossEntropyLoss()
#     criterion_reg = nn.MSELoss()
#     optimizer = optim.Adam(model.parameters(), lr=lr)
#     scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.3,
#                                   patience=patience_lr, min_lr=1e-6)

#     # 新增：准确率记录列表
#     train_loss_h, val_loss_h = [], []
#     train_reg_loss_h, val_reg_loss_h = [], []
#     train_top5_acc_h, val_top5_acc_h = [], []  # Top-5 包含准确率
#     train_weighted_acc_h, val_weighted_acc_h = [], []  # 加权预测准确率

#     best_val_loss = float('inf')
#     best_wts = copy.deepcopy(model.state_dict())
#     epochs_no_improve = 0

#     for epoch in range(1, num_epochs + 1):
#         # -------------------- 训练阶段 --------------------
#         model.train()
#         running_loss = 0.0
#         running_cls_loss = 0.0
#         running_reg_loss = 0.0
#         total_samples = 0
        
#         # 准确率统计变量
#         top5_correct = 0  # Top-5 包含真实类别的样本数
#         weighted_correct = 0  # 加权预测误差 ≤ 阈值的样本数

#         for x, y in train_loader:
#             x, y = x.to(device), y.to(device)
#             optimizer.zero_grad()
            
#             top5_classes, norm_weights, logits = model(x)
            
#             # 计算损失
#             cls_loss = criterion_cls(logits, y)
#             weighted_pred = (top5_classes.float() * norm_weights).sum(dim=1)
#             reg_loss = criterion_reg(weighted_pred, y.float())
#             total_loss = weight_cls * cls_loss + weight_reg * reg_loss
            
#             # 反向传播
#             total_loss.backward()
#             optimizer.step()
            
#             # 累计损失
#             batch_size = x.size(0)
#             running_loss += total_loss.item() * batch_size
#             running_cls_loss += cls_loss.item() * batch_size
#             running_reg_loss += reg_loss.item() * batch_size
#             total_samples += batch_size

#             # -------------------- 计算训练准确率 --------------------
#             # 1. Top-5 包含准确率：判断真实类别是否在 Top-5 中
#             # y.view(-1,1) → [B,1]，与 [B,5] 比较，any(dim=1) 表示是否存在匹配
#             is_top5 = (top5_classes == y.view(-1, 1)).any(dim=1)  # [B] 布尔值
#             top5_correct += is_top5.sum().item()

#             # 2. 加权预测准确率：绝对误差 ≤ acc_threshold 认为正确
#             weighted_error = torch.abs(weighted_pred - y.float())  # [B]
#             is_weighted_correct = (weighted_error <= acc_threshold)  # [B] 布尔值
#             weighted_correct += is_weighted_correct.sum().item()

#         # 计算训练阶段平均指标
#         train_avg_loss = running_loss / total_samples
#         train_avg_cls = running_cls_loss / total_samples
#         train_avg_reg = running_reg_loss / total_samples
#         train_top5_acc = top5_correct / total_samples  # Top-5 准确率
#         train_weighted_acc = weighted_correct / total_samples  # 加权预测准确率

#         # 记录训练指标
#         train_loss_h.append(train_avg_loss)
#         train_reg_loss_h.append(train_avg_reg)
#         train_top5_acc_h.append(train_top5_acc)
#         train_weighted_acc_h.append(train_weighted_acc)

#         # -------------------- 验证阶段 --------------------
#         model.eval()
#         running_val_loss = 0.0
#         running_val_cls = 0.0
#         running_val_reg = 0.0
#         val_total = 0
        
#         # 验证准确率统计变量
#         val_top5_correct = 0
#         val_weighted_correct = 0

#         with torch.no_grad():
#             for x, y in val_loader:
#                 x, y = x.to(device), y.to(device)
#                 top5_classes, norm_weights, logits = model(x)
                
#                 # 计算验证损失
#                 cls_loss_val = criterion_cls(logits, y)
#                 weighted_pred_val = (top5_classes.float() * norm_weights).sum(dim=1)
#                 reg_loss_val = criterion_reg(weighted_pred_val, y.float())
#                 total_loss_val = weight_cls * cls_loss_val + weight_reg * reg_loss_val
                
#                 # 累计验证损失
#                 batch_size = x.size(0)
#                 running_val_loss += total_loss_val.item() * batch_size
#                 running_val_cls += cls_loss_val.item() * batch_size
#                 running_val_reg += reg_loss_val.item() * batch_size
#                 val_total += batch_size

#                 # -------------------- 计算验证准确率 --------------------
#                 # 1. Top-5 包含准确率
#                 val_is_top5 = (top5_classes == y.view(-1, 1)).any(dim=1)
#                 val_top5_correct += val_is_top5.sum().item()

#                 # 2. 加权预测准确率
#                 val_weighted_error = torch.abs(weighted_pred_val - y.float())
#                 val_is_weighted_correct = (val_weighted_error <= acc_threshold)
#                 val_weighted_correct += val_is_weighted_correct.sum().item()

#         # 计算验证阶段平均指标
#         val_avg_loss = running_val_loss / val_total
#         val_avg_cls = running_val_cls / val_total
#         val_avg_reg = running_val_reg / val_total
#         val_top5_acc = val_top5_correct / val_total
#         val_weighted_acc = val_weighted_correct / val_total

#         # 记录验证指标
#         val_loss_h.append(val_avg_loss)
#         val_reg_loss_h.append(val_avg_reg)
#         val_top5_acc_h.append(val_top5_acc)
#         val_weighted_acc_h.append(val_weighted_acc)

#         # 打印日志（新增准确率指标）
#         print(f'Epoch {epoch:3d}/{num_epochs} | '
#               f'Train Loss: {train_avg_loss:.4f} (cls: {train_avg_cls:.4f}, reg: {train_avg_reg:.4f}) | '
#               f'Train Acc: Top5={train_top5_acc:.4f}, Weighted={train_weighted_acc:.4f} | '
#               f'Val Loss: {val_avg_loss:.4f} (cls: {val_avg_cls:.4f}, reg: {val_avg_reg:.4f}) | '
#               f'Val Acc: Top5={val_top5_acc:.4f}, Weighted={val_weighted_acc:.4f}')

#         # 学习率调度和最优模型保存
#         scheduler.step(val_avg_loss)
#         if val_avg_loss < best_val_loss:
#             best_val_loss = val_avg_loss
#             best_wts = copy.deepcopy(model.state_dict())
#             epochs_no_improve = 0
#             torch.save(best_wts, model_path)
#             print(f'Updated best model (val loss: {best_val_loss:.4f})')
#         else:
#             epochs_no_improve += 1
#             if epochs_no_improve >= patience_es:
#                 print(f'Early stopping at epoch {epoch}')
#                 break

#     # 加载最优模型
#     model.load_state_dict(best_wts)
#     print(f'Best model saved to {model_path}')

#     # -------------------- 绘图（新增准确率曲线） --------------------
#     plt.figure(figsize=(16, 10))
    
#     # 1. 总损失曲线
#     plt.subplot(2, 2, 1)
#     plt.plot(train_loss_h, label='Train Total Loss', linewidth=2)
#     plt.plot(val_loss_h, label='Val Total Loss', linewidth=2)
#     plt.xlabel('Epoch')
#     plt.ylabel('Loss')
#     plt.legend()
#     plt.grid(alpha=0.3)
    
#     # 2. 核心回归损失曲线
#     plt.subplot(2, 2, 2)
#     plt.plot(train_reg_loss_h, label='Train Weighted MSE', linewidth=2)
#     plt.plot(val_reg_loss_h, label='Val Weighted MSE', linewidth=2)
#     plt.xlabel('Epoch')
#     plt.ylabel('MSE Loss')
#     plt.legend()
#     plt.grid(alpha=0.3)
    
#     # 3. Top-5 包含准确率曲线
#     plt.subplot(2, 2, 3)
#     plt.plot(train_top5_acc_h, label='Train Top-5 Acc', linewidth=2)
#     plt.plot(val_top5_acc_h, label='Val Top-5 Acc', linewidth=2)
#     plt.xlabel('Epoch')
#     plt.ylabel('Accuracy')
#     plt.legend()
#     plt.grid(alpha=0.3)
#     plt.ylim(0, 1.05)  # 准确率范围固定在 0-1.05，更直观
    
#     # 4. 加权预测准确率曲线
#     plt.subplot(2, 2, 4)
#     plt.plot(train_weighted_acc_h, label='Train Weighted Acc', linewidth=2)
#     plt.plot(val_weighted_acc_h, label='Val Weighted Acc', linewidth=2)
#     plt.xlabel('Epoch')
#     plt.ylabel('Accuracy')
#     plt.legend()
#     plt.grid(alpha=0.3)
#     plt.ylim(0, 1.05)
    
#     plt.tight_layout()
#     plt.savefig(curve_path, dpi=300, bbox_inches='tight')
#     plt.show()

#     return model

# # -------------------- 推理示例 --------------------
# def infer_example(model, data_dir, num_samples=10, acc_threshold=1.0):
#     transform = transforms.Compose([
#         transforms.Grayscale(num_output_channels=1),
#         transforms.ToTensor(),
#         transforms.Normalize([0.5], [0.5])
#     ])
#     dataset = datasets.ImageFolder(data_dir, transform=transform)
#     loader = DataLoader(dataset, batch_size=num_samples, shuffle=True)
    
#     device = next(model.parameters()).device
#     model.eval()
    
#     with torch.no_grad():
#         x, y = next(iter(loader))
#         x, y = x.to(device), y.to(device)
#         weighted_pred = model(x, is_infer=True)
        
#         # 打印结果（包含是否正确的判断）
#         print(f'\n推理示例（误差阈值={acc_threshold}）：')
#         print('-' * 60)
#         print(f'{"Sample":<8} {"True Value":<12} {"Pred Value":<12} {"Error":<8} {"Correct"}')
#         print('-' * 60)
#         for i in range(num_samples):
#             true_val = y[i].item()
#             pred_val = weighted_pred[i].item()
#             error = abs(true_val - pred_val)
#             correct = error <= acc_threshold
#             print(f'{i+1:<8} {true_val:<12} {pred_val:.2f}<12 {error:.2f}<8 {correct!s:<6}')

# if __name__ == '__main__':
#     # 训练模型
#     data_dir = '/home/ss/Videos/NeRV-master/decode_datapageNet/dataset_复用/train_dataset5.0'
#     trained_model = train_model(
#         data_dir=data_dir,
#         batch_size=64,
#         num_epochs=200,
#         lr=1e-4,
#         weight_cls=0.3,
#         weight_reg=0.7,
#         acc_threshold=1.0  # 可根据需求调整（如误差≤2则认为正确，设为2.0）
#     )
    
#     # 推理示例
#     # infer_example(trained_model, data_dir, num_samples=10, acc_threshold=1.0)



# #!/usr/bin/env python
# # -*- coding: utf-8 -*-
# import torch, torch.nn as nn, torch.optim as optim
# from torch.utils.data import DataLoader, random_split
# from torchvision import datasets, transforms
# from torch.optim.lr_scheduler import ReduceLROnPlateau
# import copy, math, matplotlib.pyplot as plt

# # ---------- 1. 微型 Transformer ----------
# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, max_len=128):
#         super().__init__()
#         pe = torch.zeros(max_len, d_model)
#         pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
#         div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(pos * div)
#         pe[:, 1::2] = torch.cos(pos * div)
#         self.register_buffer('pe', pe)

#     def forward(self, x):
#         return x + self.pe[:x.size(1)]


# class TransformerCls(nn.Module):
#     def __init__(self, num_classes=256, d_model=128, nhead=8, num_layers=4, dropout=0.1):
#         super().__init__()
#         # 1) 32×32 → 64 个 4×4 patch，通道 1→d_model
#         self.patch_size = 4
#         self.n_patches = (32 // self.patch_size) ** 2  # 64
#         self.patch_proj = nn.Conv2d(1, d_model, kernel_size=self.patch_size, stride=self.patch_size)

#         # 2) 位置编码 + Transformer Encoder
#         self.pos_enc = PositionalEncoding(d_model, max_len=self.n_patches + 1)
#         encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
#                                                    dropout=dropout, activation='gelu', batch_first=True)
#         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

#         # 3) 分类头
#         self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
#         self.fc = nn.Sequential(
#             nn.LayerNorm(d_model),
#             nn.Linear(d_model, num_classes)
#         )

#     def forward(self, x):
#         # x: [B, 1, 32, 32]
#         B = x.size(0)
#         patches = self.patch_proj(x)                       # [B, d_model, 8, 8]
#         patches = patches.flatten(2).transpose(1, 2)       # [B, 64, d_model]

#         cls_tokens = self.cls_token.expand(B, -1, -1)      # [B, 1, d_model]
#         seq = torch.cat([cls_tokens, patches], dim=1)      # [B, 65, d_model]
#         seq = self.pos_enc(seq)
#         out = self.transformer(seq)                        # [B, 65, d_model]
#         cls_out = out[:, 0]                                # [B, d_model]
#         return self.fc(cls_out)                            # [B, 256]


# # ---------- 2. 训练 ----------
# def train_model(data_dir,
#                 batch_size=128,
#                 num_epochs=200,
#                 lr=3e-4,
#                 patience=10,
#                 model_path='number_transformer_best.pth',
#                 curve_path='curve_transformer.png'):
#     transform = transforms.Compose([
#         transforms.Grayscale(num_output_channels=1),
#         transforms.ToTensor(),
#         transforms.Normalize([0.5], [0.5])
#     ])
#     dataset = datasets.ImageFolder(data_dir, transform=transform)
#     train_set, val_set = random_split(dataset, [int(0.8 * len(dataset)),
#                                                 len(dataset) - int(0.8 * len(dataset))])
#     train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4)
#     val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=4)

#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     model = TransformerCls().to(device)
#     criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
#     optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
#     scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=patience, min_lr=1e-6)

#     train_loss_h, val_loss_h = [], []
#     train_acc_h, val_acc_h = [], []
#     best_val_loss = float('inf')
#     best_wts = copy.deepcopy(model.state_dict())

#     for epoch in range(1, num_epochs + 1):
#         # ---- 训练 ----
#         model.train()
#         running_loss, correct, total = 0.0, 0, 0
#         for x, y in train_loader:
#             x, y = x.to(device), y.to(device)
#             optimizer.zero_grad()
#             out = model(x)
#             loss = criterion(out, y)
#             loss.backward()
#             optimizer.step()

#             running_loss += loss.item() * x.size(0)
#             _, pred = torch.max(out, 1)
#             total += y.size(0)
#             correct += (pred == y).sum().item()
#         tr_loss = running_loss / total
#         tr_acc = correct / total
#         train_loss_h.append(tr_loss)
#         train_acc_h.append(tr_acc)

#         # ---- 验证 ----
#         model.eval()
#         running_loss, correct, total = 0.0, 0, 0
#         with torch.no_grad():
#             for x, y in val_loader:
#                 x, y = x.to(device), y.to(device)
#                 out = model(x)
#                 loss = criterion(out, y)
#                 running_loss += loss.item() * x.size(0)
#                 _, pred = torch.max(out, 1)
#                 total += y.size(0)
#                 correct += (pred == y).sum().item()
#         val_loss = running_loss / total
#         val_acc = correct / total
#         val_loss_h.append(val_loss)
#         val_acc_h.append(val_acc)

#         print(f'Epoch {epoch:3d}/{num_epochs}  '
#               f'Train loss: {tr_loss:.4f} acc: {tr_acc:.4f}  '
#               f'Val loss: {val_loss:.4f} acc: {val_acc:.4f}')

#         scheduler.step(val_loss)
#         if val_loss < best_val_loss:
#             best_val_loss = val_loss
#             best_wts = copy.deepcopy(model.state_dict())

#     model.load_state_dict(best_wts)
#     torch.save(model.state_dict(), model_path)
#     print(f'Transformer model saved to {model_path}')

#     # ---- 绘图 ----
#     plt.figure(figsize=(14, 6))
#     plt.subplot(1, 2, 1)
#     plt.plot(train_loss_h, label='Train loss'); plt.plot(val_loss_h, label='Val loss')
#     plt.legend(); plt.grid()
#     plt.subplot(1, 2, 2)
#     plt.plot(train_acc_h, label='Train acc'); plt.plot(val_acc_h, label='Val acc')
#     plt.legend(); plt.grid()
#     plt.tight_layout(); plt.savefig(curve_path, dpi=300); plt.show()


# # ---------- 运行 ----------
# if __name__ == '__main__':
#     train_model(data_dir='/home/ss/Videos/NeRV-master/decode_datapageNet/dataset_复用/train_dataset5.0')