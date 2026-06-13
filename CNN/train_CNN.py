import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

class OptimizedNumberNet(nn.Module):
    """
    优化后的数字识别网络
    输入: 16x16 灰度图像
    输出: 0-255 的256分类
    """
    def __init__(self, num_classes=256, center_size=16, edge_weight=0.1):
        super(OptimizedNumberNet, self).__init__()
        
        # ----- 添加空间掩码层（固定，不可训练）-----
        self.register_buffer('spatial_mask', self._create_mask(center_size, edge_weight))

        # 特征提取部分 - 使用3层卷积块，逐步提取特征
        self.features = nn.Sequential(
            # Block 1: 16x16 -> 16x16 -> 8x8
            nn.Conv2d(1, 32, kernel_size=9, padding=4),
            # nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),           # 批归一化稳定训练
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.5),           # 空间dropout
            
            # Block 2: 8x8 -> 8x8 -> 4x4
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.5),
            
            # Block 3: 4x4 -> 4x4 (深层特征)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.5),
        )
        
        # 全局平均池化替代Flatten，减少参数量
        self.gap = nn.AdaptiveAvgPool2d(1)
        
        # 轻量分类器
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
        self._initialize_weights()
    
    def _create_mask(self, center_size, edge_weight):
        """生成固定掩码：中心 center_size×center_size 区域权重为1，边缘为 edge_weight"""
        # 假设输入固定为 20x20
        input_h, input_w = 20, 20
        mask = torch.ones(1, 1, input_h, input_w) * edge_weight
        
        # 计算中心区域起始坐标
        start_h = (input_h - center_size) // 2
        start_w = (input_w - center_size) // 2
        mask[:, :, start_h:start_h+center_size, start_w:start_w+center_size] = 1.0
        return mask

    def _initialize_weights(self):
        """He初始化，适合ReLU激活"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # mask = self.spatial_mask.expand(x.size(0), -1, -1, -1)  # 扩展到batch维度
        # x = x * mask
        x = self.features(x)
        x = self.gap(x)      # 输出: [B, 128, 1, 1]
        x = self.classifier(x)
        return x


def train_model():
    # 2. 定义数据转换
    # 输入保持16x16，与Table 2结构一致但适配16x16输入
    data_transforms = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        # transforms.Resize((16, 16)),  # 保持16x16输入
        transforms.ToTensor(),
        # 可选: 归一化
        # transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # 3. 加载数据集
    data_dir = '/home/tangcheng/liyuan/decode_datapageNet/dataset/复用60微米/train_dataset_20'
    dataset = datasets.ImageFolder(root=data_dir, transform=data_transforms)

    # 划分训练集和验证集 (8:2)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    # 创建数据加载器
    batch_size = 10
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    # 4. 设置设备、模型、损失函数和优化器
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 输出256类 (0-255)
    # model = OptimizedNumberNet(num_classes=256).to(device)
    model = OptimizedNumberNet(num_classes=256, center_size=16, edge_weight=0.1).to(device)
    
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    # optimizer = optim.Adam(model.parameters(), lr=0.0001, betas=(0.9, 0.999))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    
    # ========== 新增：保存最佳模型的变量 ==========
    best_val_acc = 0.0
    best_epoch = 0
    model_save_path = '/home/tangcheng/liyuan/decode_datapageNet/CNN/number_classifier1.pth' #

    # 5. 训练参数与数据记录
    num_epochs = 200
    
    # 初始化历史记录列表
    train_loss_history = []
    val_loss_history = []
    train_acc_history = []
    val_acc_history = []

    print(f"\n开始训练，最佳模型将保存在: {model_save_path}")
    print("="*60)

    # 6. 核心训练循环
    for epoch in range(num_epochs):
        # -------------------------- 训练阶段 --------------------------
        model.train()
        train_running_loss = 0.0
        train_correct = 0
        train_total = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            # 统计
            train_running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        train_epoch_loss = train_running_loss / train_total
        train_epoch_acc = train_correct / train_total
        train_loss_history.append(train_epoch_loss)
        train_acc_history.append(train_epoch_acc)

        # -------------------------- 验证阶段 --------------------------
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_epoch_loss = val_running_loss / val_total
        val_epoch_acc = val_correct / val_total
        val_loss_history.append(val_epoch_loss)
        val_acc_history.append(val_epoch_acc)

        # -------------------------- 更新学习率 --------------------------
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()  # 每个epoch结束后更新学习率    

        # ==================== 关键：保存最佳模型 ====================
        is_best = val_epoch_acc > best_val_acc
        if is_best:
            best_val_acc = val_epoch_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), model_save_path)
            save_mark = " ★ BEST"
        else:
            save_mark = ""

        # -------------------------- 打印结果 --------------------------
        print(f"Epoch [{epoch+1:3d}/{num_epochs:3d}]")
        print(f"Train | Loss: {train_epoch_loss:.4f} | Acc: {train_epoch_acc:.4f}")
        print(f"Val   | Loss: {val_epoch_loss:.4f} | Acc: {val_epoch_acc:.4f}")
        print("-" * 60)

    # # 7. 保存模型
    # model_save_path = '/home/tangcheng/liyuan/decode_datapageNet/CNN/number_classifier.pth'
    # torch.save(model.state_dict(), model_save_path)
    # print(f"\nTraining completed! Model saved to: {model_save_path}")

    # 8. 绘制训练/验证曲线
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # 损失曲线
    ax1.plot(range(1, num_epochs+1), train_loss_history, 
             label='Train Loss', color='#1f77b4', linewidth=2)
    ax1.plot(range(1, num_epochs+1), val_loss_history, 
             label='Val Loss', color='#ff7f0e', linewidth=2, linestyle='--')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # 准确率曲线
    ax2.plot(range(1, num_epochs+1), train_acc_history, 
             label='Train Accuracy', color='#1f77b4', linewidth=2)
    ax2.plot(range(1, num_epochs+1), val_acc_history, 
             label='Val Accuracy', color='#ff7f0e', linewidth=2, linestyle='--')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Training & Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1.05)

    plt.tight_layout()

    curve_save_path = '/home/tangcheng/liyuan/decode_datapageNet/CNN/train_validation_curves.png'
    plt.savefig(curve_save_path, dpi=300, bbox_inches='tight')
    print(f"Training curves saved to: {curve_save_path}")

    plt.show()


# 执行训练
if __name__ == '__main__':
    train_model()