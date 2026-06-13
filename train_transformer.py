import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import math


class PatchEmbed(nn.Module):
    """
    图像分块嵌入层
    输入: [B, 1, 16, 16]
    输出: [B, num_patches, embed_dim]
    """
    def __init__(self, img_size=16, patch_size=2, in_channels=1, embed_dim=128):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2  # (16/2)^2 = 64个patches
        
        # 使用卷积实现patch embedding
        self.proj = nn.Conv2d(in_channels, embed_dim, 
                              kernel_size=patch_size, stride=patch_size)
        
    def forward(self, x):
        # x: [B, 1, 16, 16] -> [B, embed_dim, 8, 8] -> [B, 64, embed_dim]
        x = self.proj(x)  # [B, 128, 8, 8]
        x = x.flatten(2)  # [B, 128, 64]
        x = x.transpose(1, 2)  # [B, 64, 128]
        return x


class MultiHeadAttention(nn.Module):
    """
    多头自注意力机制 (MSA)
    """
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert embed_dim % num_heads == 0, "embed_dim必须能被num_heads整除"
        
        # Q, K, V的线性投影
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        B, N, C = x.shape
        
        # 生成Q, K, V: [B, N, 3*C] -> [B, N, 3, num_heads, head_dim] -> [3, B, num_heads, N, head_dim]
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, num_heads, N, head_dim]
        
        # 注意力计算
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)  # [B, num_heads, N, N]
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        # 加权求和并重塑
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)  # [B, N, C]
        x = self.proj(x)
        x = self.dropout(x)
        return x


class MLP(nn.Module):
    """
    Transformer中的前馈神经网络 (FFN)
    扩展比通常为4
    """
    def __init__(self, in_features, hidden_features=None, dropout=0.1):
        super().__init__()
        hidden_features = hidden_features or in_features * 4
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """
    标准Transformer编码器块
    Pre-Norm结构: LayerNorm -> Attention/MLP -> 残差连接
    """
    def __init__(self, embed_dim, num_heads, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, int(embed_dim * mlp_ratio), dropout)
        
    def forward(self, x):
        # 残差连接
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer(nn.Module):
    """
    Vision Transformer for 16x16 grayscale image -> 256 classes (0-255)
    
    关键设计考虑：
    1. 输入16x16很小，patch_size选2（得到64个patches，足够序列长度）
    2. 不选4是因为16/4=4，只有16个patches，信息可能不足
    3. embed_dim选128保持轻量（原CNN约500K参数，这个约600K）
    4. depth=6平衡容量和训练稳定性
    """
    def __init__(self, img_size=16, patch_size=2, in_channels=1, 
                 num_classes=256, embed_dim=128, depth=6, num_heads=4, 
                 mlp_ratio=4, dropout=0.1):
        super().__init__()
        
        # 1. Patch Embedding: 16x16 -> 8x8 grid of 2x2 patches -> 64 tokens
        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches  # 64
        
        # 2. 可学习的[CLS] token用于分类
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # 3. 位置编码 (64 patches + 1 cls token = 65 positions)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)
        
        # 4. Transformer编码器堆叠
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        
        # 5. 层归一化
        self.norm = nn.LayerNorm(embed_dim)
        
        # 6. 分类头: 256 classes对应输出0-255
        self.head = nn.Linear(embed_dim, num_classes)
        
        # 初始化
        self._init_weights()
        
    def _init_weights(self):
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)
        # 分类头使用较小初始化
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        
    def forward(self, x):
        B = x.shape[0]
        
        # Patch embedding: [B, 64, 128]
        x = self.patch_embed(x)
        
        # 添加CLS token: [B, 1, 128] -> [B, 65, 128]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        # 加位置编码
        x = x + self.pos_embed
        x = self.dropout(x)
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # 最终归一化
        x = self.norm(x)
        
        # 取CLS token输出分类: [B, 128] -> [B, 256]
        cls_output = x[:, 0]
        x = self.head(cls_output)
        return x


def train_model():
    # 数据转换 - 关键修正：Resize到16x16而非32x32！
    data_transforms = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((16, 16)),  # 修正：16x16输入
        transforms.ToTensor(),
        # 针对小图像的轻量数据增强
        transforms.RandomRotation(3),  # 小角度旋转
        transforms.RandomAffine(degrees=0, translate=(0.03, 0.03)),  # 轻微平移
    ])

    # 数据集路径
    data_dir = '/home/tangcheng/liyuan/decode_datapageNet/dataset_复用/train_dataset_100'
    dataset = datasets.ImageFolder(root=data_dir, transform=data_transforms)

    # 划分训练集和验证集
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    # 数据加载器
    batch_size = 128  # 可适当增大，ViT内存效率较好
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                              shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                            shuffle=False, num_workers=2, pin_memory=True)

    # 设备
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 初始化模型
    model = VisionTransformer(
        img_size=16,        # 输入16x16
        patch_size=2,       # 2x2 patches -> 64 patches
        in_channels=1,      # 灰度图
        num_classes=256,    # 输出0-255
        embed_dim=128,      # 嵌入维度
        depth=6,            # 6层Transformer
        num_heads=4,        # 4头注意力
        mlp_ratio=4,        # MLP隐藏层扩展4倍
        dropout=0.1
    ).to(device)
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: Vision Transformer (16x16 -> 256 classes)")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Patches: 8x8 = 64 (patch_size=2)")
    print(f"Sequence length: 65 (64 patches + 1 CLS token)\n")

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    
    # 学习率调度：带预热的余弦退火
    def lr_lambda(epoch):
        warmup_epochs = 10
        if epoch < warmup_epochs:
            return epoch / warmup_epochs
        else:
            progress = (epoch - warmup_epochs) / (num_epochs - warmup_epochs)
            return 0.5 * (1 + math.cos(math.pi * progress))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # 训练参数
    num_epochs = 100
    train_loss_history = []
    val_loss_history = []
    train_acc_history = []
    val_acc_history = []

    # 早停机制
    best_val_acc = 0.0
    patience = 20
    patience_counter = 0

    # 训练循环
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        train_running_loss = 0.0
        train_correct = 0
        train_total = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)  # [B, 1, 16, 16]
            labels = labels.to(device, non_blocking=True)  # [B]，值域0-255

            optimizer.zero_grad()
            outputs = model(inputs)  # [B, 256]
            loss = criterion(outputs, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)  # 预测类别0-255
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        train_epoch_loss = train_running_loss / train_total
        train_epoch_acc = train_correct / train_total
        train_loss_history.append(train_epoch_loss)
        train_acc_history.append(train_epoch_acc)

        # 验证阶段
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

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

        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()

        print(f"Epoch [{epoch+1:3d}/{num_epochs:3d}] | LR: {current_lr:.6f}")
        print(f"Train | Loss: {train_epoch_loss:.4f} | Acc: {train_epoch_acc:.4f}")
        print(f"Val   | Loss: {val_epoch_loss:.4f} | Acc: {val_epoch_acc:.4f}")
        print("-" * 60)

        # 保存最佳模型
        if val_epoch_acc > best_val_acc:
            best_val_acc = val_epoch_acc
            patience_counter = 0
            best_model_path = '/home/tangcheng/liyuan/decode_datapageNet/vit_16x16_best.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_epoch_acc,
            }, best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping triggered at epoch {epoch+1}")
                break

    # 保存最终模型
    final_model_path = '/home/tangcheng/liyuan/decode_datapageNet/vit_16x16_final.pth'
    torch.save(model.state_dict(), final_model_path)
    print(f"\nTraining completed! Best Val Acc: {best_val_acc:.4f}")

    # 绘制曲线
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    epochs_range = range(1, len(train_loss_history) + 1)
    
    ax1.plot(epochs_range, train_loss_history, label='Train Loss', color='#1f77b4', linewidth=2)
    ax1.plot(epochs_range, val_loss_history, label='Val Loss', color='#ff7f0e', linewidth=2, linestyle='--')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('ViT (16x16) - Loss Curves', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs_range, train_acc_history, label='Train Acc', color='#1f77b4', linewidth=2)
    ax2.plot(epochs_range, val_acc_history, label='Val Acc', color='#ff7f0e', linewidth=2, linestyle='--')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('ViT (16x16) - Accuracy Curves', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1.05)

    plt.tight_layout()
    curve_path = '/home/tangcheng/liyuan/decode_datapageNet/vit_16x16_curves.png'
    plt.savefig(curve_path, dpi=300, bbox_inches='tight')
    print(f"Curves saved to: {curve_path}")
    plt.show()


if __name__ == '__main__':
    train_model()