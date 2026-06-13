import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# 按照2022年日本论文中的CNN模型
class NumberNet(nn.Module):
    def __init__(self, num_classes=256):  # 0-255共256个类别
        super(NumberNet, self).__init__()
        self.features = nn.Sequential(
            # 第一层卷积: 输入 1x16x16, 输出 32x16x16
            # 9x9卷积核, SAME填充(保持尺寸16x16), stride=1
            # padding = (9-1)//2 = 4
            nn.Conv2d(1, 32, kernel_size=9, padding=4),
            nn.ReLU(inplace=True),
            
            # 池化层: 2x2, 输出 32x8x8 (16/2=8)
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # 第二层卷积: 输入 32x8x8, 输出 64x6x6
            # 3x3卷积核, VALID填充(不填充), stride=1
            # 8-3+1=6, 所以输出6x6
            nn.Conv2d(32, 64, kernel_size=3, padding=0),
            nn.ReLU(inplace=True),
            
            # 第一个Dropout层 (rate=0.5)
            nn.Dropout(0.5),
        )
        
        self.classifier = nn.Sequential(
            # Flatten: 64*6*6 = 2304
            # 全连接层: 2304 -> 1024
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            
            # 第二个Dropout层 (rate=0.7)
            nn.Dropout(0.7),
            
            # 输出层: 1024 -> 256 (对应0-255)
            nn.Linear(1024, num_classes)
            # 注意: CrossEntropyLoss已经包含softmax，不需要额外添加
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)  # 展平为 [batch, 2304]
        x = self.classifier(x)
        return x


def train_model():
    # 2. 定义数据转换
    # 输入保持16x16，与Table 2结构一致但适配16x16输入
    data_transforms = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((16, 16)),  # 保持16x16输入
        transforms.ToTensor(),
        # 可选: 归一化
        # transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # 3. 加载数据集
    data_dir = '/home/tangcheng/liyuan/decode_datapageNet/dataset/复用60微米/train_dataset'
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
    model = NumberNet(num_classes=256).to(device)
    
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=0.0001, betas=(0.9, 0.999))

    # 5. 训练参数与数据记录
    num_epochs = 30
    
    # 初始化历史记录列表
    train_loss_history = []
    val_loss_history = []
    train_acc_history = []
    val_acc_history = []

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

        # -------------------------- 打印结果 --------------------------
        print(f"Epoch [{epoch+1:3d}/{num_epochs:3d}]")
        print(f"Train | Loss: {train_epoch_loss:.4f} | Acc: {train_epoch_acc:.4f}")
        print(f"Val   | Loss: {val_epoch_loss:.4f} | Acc: {val_epoch_acc:.4f}")
        print("-" * 60)

    # 7. 保存模型
    model_save_path = '/home/tangcheng/liyuan/decode_datapageNet/CNN对照/number_classifier.pth'
    torch.save(model.state_dict(), model_save_path)
    print(f"\nTraining completed! Model saved to: {model_save_path}")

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

    curve_save_path = '/home/tangcheng/liyuan/decode_datapageNet/CNN对照/train_validation_curves.png'
    plt.savefig(curve_save_path, dpi=300, bbox_inches='tight')
    print(f"Training curves saved to: {curve_save_path}")

    plt.show()


# 执行训练
if __name__ == '__main__':
    train_model()