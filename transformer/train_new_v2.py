import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision import transforms
import matplotlib.pyplot as plt
import numpy as np
import os
from PIL import Image


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x

        keep_prob = 1 - self.drop_prob

        shape = (x.shape[0],) + (1,) * (x.ndim - 1)

        random_tensor = keep_prob + torch.rand(
            shape,
            dtype=x.dtype,
            device=x.device
        )

        random_tensor.floor_()

        return x.div(keep_prob) * random_tensor

class ModelEMA:
    """指数移动平均：在验证时使用 EMA 权重可获得更稳定准确的评估"""
    def __init__(self, model, decay=0.9999):
        self.ema = {k: v.clone().detach() for k, v in model.state_dict().items()}
        self.decay = decay

    def update(self, model):
        for k, v in model.state_dict().items():
            self.ema[k] = self.decay * self.ema[k] + (1 - self.decay) * v

    def apply(self, model):
        """临时替换模型权重为 EMA 权重，返回原始权重用于恢复"""
        original = {k: v.clone().detach() for k, v in model.state_dict().items()}
        model.load_state_dict(self.ema)
        return original

    def restore(self, model, original):
        model.load_state_dict(original)

class ConvBlock(nn.Module):

    def __init__(self, in_ch, out_ch):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_ch,
            out_ch,
            3,
            padding=1,
            bias=False
        )

        self.norm1 = nn.GroupNorm(num_groups=min(4, out_ch), num_channels=out_ch)

        self.conv2 = nn.Conv2d(
            out_ch,
            out_ch,
            3,
            padding=1,
            bias=False
        )

        self.norm2 = nn.GroupNorm(num_groups=min(4, out_ch), num_channels=out_ch)

        self.act = nn.GELU()

        if in_ch != out_ch:
            self.shortcut = nn.Conv2d(
                in_ch,
                out_ch,
                1,
                bias=False
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):

        residual = self.shortcut(x)

        x = self.act(self.norm1(self.conv1(x)))

        x = self.norm2(self.conv2(x))

        x = x + residual

        x = self.act(x)

        return x

class PatchEmbed(nn.Module):
    """
    图像分块嵌入层 - 适配3通道RGB输入
    输入: [B, 1, 16, 16]
    输出: [B, num_patches, embed_dim]
    """
    def __init__(self, img_size=16, patch_size=2, in_channels=1, embed_dim=128):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        # self.stem = nn.Sequential(

        #     nn.Conv2d(
        #         in_channels,
        #         32,
        #         kernel_size=3,
        #         stride=1,
        #         padding=1
        #     ),
        #     nn.BatchNorm2d(32),
        #     nn.GELU(),

        #     nn.Conv2d(
        #         32,
        #         64,
        #         kernel_size=3,
        #         stride=1,
        #         padding=1
        #     ),
        #     nn.BatchNorm2d(64),
        #     nn.GELU(),
        # )

        # self.proj = nn.Conv2d(
        #     64,
        #     embed_dim,
        #     kernel_size=patch_size,
        #     stride=patch_size
        # )
        # self.proj = nn.Conv2d(in_channels, embed_dim, 
        #                       kernel_size=patch_size, stride=patch_size)
        
        self.stem = nn.Sequential(
            ConvBlock(1,32),
            ConvBlock(32,64),
            ConvBlock(64,128),
        )

        self.proj = nn.Conv2d(
            128,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        self.norm = nn.LayerNorm(embed_dim)


    def forward(self, x): 
        x = self.stem(x)
        x = self.proj(x) 
        x = x.flatten(2)
        x = x.transpose(1, 2)

        x = self.norm(x)
        return x

class PositionEmbedding2D(nn.Module):

    def __init__(self, grid_size, embed_dim):

        super().__init__()

        self.row_embed = nn.Parameter(
            torch.randn(grid_size, embed_dim // 2)
        )

        self.col_embed = nn.Parameter(
            torch.randn(grid_size, embed_dim // 2)
        )

    def forward(self):

        H = self.row_embed.shape[0]
        W = self.col_embed.shape[0]

        pos = []

        for i in range(H):
            for j in range(W):

                pos.append(
                    torch.cat(
                        [
                            self.row_embed[i],
                            self.col_embed[j]
                        ],
                        dim=0
                    )
                )

        pos = torch.stack(pos)

        return pos.unsqueeze(0)

class SwiGLU(nn.Module):
    def __init__(self, d_model, expand=4):
        super().__init__()
        hidden = int(expand * d_model * 2 / 3)
        self.gate_proj = nn.Linear(d_model, hidden, bias=False)
        self.up_proj = nn.Linear(d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d_model, bias=False)
        self.act = nn.SiLU()

    def forward(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        gated = self.act(gate) * up
        return self.down_proj(gated)


# --------------------transformer 模块----------------------
class TransformerBlock(nn.Module):
    def __init__(self, dim, nhead, dim_feedforward, dropout=0.1, drop_path=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = SwiGLU(d_model=dim)

        self.ls1 = nn.Parameter(torch.ones(dim) * 1e-5)
        self.ls2 = nn.Parameter(torch.ones(dim) * 1e-5)
        self.drop_path1 = DropPath(drop_path)
        self.drop_path2 = DropPath(drop_path)

    def forward(self,x):
        tmp = self.norm1(x)
        x = x + self.drop_path1(self.attn(tmp, tmp, tmp)[0]) * self.ls1
        x = x + self.drop_path2(self.ffn(self.norm2(x))) * self.ls2
        return x



class VisionTransformerClassifier(nn.Module):
    """
    Vision Transformer for 16x16 RGB image -> 256分类 (0-255)
    """
    def __init__(self, img_size=16, patch_size=2, in_channels=1, 
                 num_classes=256, embed_dim=128, depth=6, num_heads=4, 
                 mlp_ratio=4, dropout=0.1):
        super().__init__()
        
        # Patch Embedding
        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches
        
        # CLS Token + 位置编码
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        grid_size = img_size // patch_size

        self.pos_embed = PositionEmbedding2D(grid_size, embed_dim)
        self.cls_pos_embed = nn.Parameter(torch.zeros(1,1,embed_dim))
        self.dropout = nn.Dropout(dropout)
        
        # Transformer编码器
        dim_feedforward = mlp_ratio * embed_dim
        # self.blocks = nn.ModuleList([
        #     TransformerBlock(embed_dim, num_heads, dim_feedforward, dropout)
        #     for _ in range(depth)
        # ])
        dpr = torch.linspace(0, 0.2, depth).tolist()

        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim,
                num_heads,
                dim_feedforward,
                dropout,
                dpr[i]
            )
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        
        # 分类头：256类输出（2层 MLP）
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, num_classes)
        )

        # 序数回归辅助头：预测像素值 (0-255)，增强序数感知
        self.reg_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1)
        )
        
        self._init_weights()
        
    def _init_weights(self):
        nn.init.normal_(self.cls_token, std=0.02)
        # nn.init.normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.pos_embed.row_embed, std=0.02)
        nn.init.normal_(self.pos_embed.col_embed, std=0.02)
        for layer in self.head:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        for layer in self.reg_head:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        nn.init.normal_(self.cls_pos_embed,std=0.02)
        
    def forward(self, x):
        B = x.shape[0]
        
        # Patch embedding， [B, img_size/patch_size ** 2， embed_dim]
        x = self.patch_embed(x)
        
        # # 添加CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        # # [B, 65, embed_dim]
        x = torch.cat([cls_tokens, x], dim=1)
        
        # 加位置编码
        # x = x + self.pos_embed
        pos = self.pos_embed().to(x.device)
        pos = torch.cat(
            [
                self.cls_pos_embed,
                pos
            ],
            dim=1
        )
        x = x + pos
        x = self.dropout(x)
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # 最终归一化
        x = self.norm(x)
        
        # 取CLS token输出，B, embed_dim
        cls_output = x[:, 0]
        # cls_output = x.mean(dim=1)
        cls_logits = self.head(cls_output)
        reg_value = self.reg_head(cls_output)  # 回归预测像素值
        return cls_logits, reg_value


class ClassificationImageFolder(Dataset):
    """
    自定义Dataset：ImageFolder格式，256分类
    文件夹名：000, 001, ..., 255 对应类别 0, 1, ..., 255
    """
    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform
        self.samples = []
        self.class_to_idx = {}
        
        # 扫描所有文件夹
        for class_name in sorted(os.listdir(root)):
            class_path = os.path.join(root, class_name)
            if not os.path.isdir(class_path):
                continue
            
            # 将文件夹名转为类别索引（000->0, 001->1, ..., 255->255）
            try:
                class_idx = int(class_name)
                if not (0 <= class_idx <= 255):
                    continue
            except ValueError:
                continue
            
            self.class_to_idx[class_name] = class_idx
            
            # 遍历该文件夹下的所有图像
            for fname in os.listdir(class_path):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff', '.webp')):
                    path = os.path.join(class_path, fname)
                    self.samples.append((path, class_idx))
        
        if len(self.samples) == 0:
            raise RuntimeError(f"在 {root} 中未找到任何图像样本！请检查路径和文件格式。")
        
        print(f"找到 {len(self.samples)} 个样本，{len(self.class_to_idx)} 个类别")
        print(f"类别范围: {min(self.class_to_idx.values())} - {max(self.class_to_idx.values())}")
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('L')
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.long)  # 注意：分类用long类型


def cutmix_data(x, y, alpha=0.2, prob=0.3):
    """CutMix for 16x16 grayscale images with small box sizes"""
    if torch.rand(1).item() > prob:
        return x, y, y, torch.tensor(1.0, device=x.device)

    lam = np.random.beta(alpha, alpha)
    rand_index = torch.randperm(x.size(0))

    y_a, y_b = y, y[rand_index]

    # 2-5 pixel box for 16x16 images
    box_h = torch.randint(2, 6, (1,)).item()
    box_w = torch.randint(2, 6, (1,)).item()
    cx = torch.randint(0, x.size(2) - box_w + 1, (1,)).item()
    cy = torch.randint(0, x.size(3) - box_h + 1, (1,)).item()

    x_mixed = x.clone()
    x_mixed[:, :, cy:cy + box_h, cx:cx + box_w] = x[rand_index, :, cy:cy + box_h, cx:cx + box_w]

    lam_actual = 1 - (box_h * box_w) / (x.size(2) * x.size(3))
    return x_mixed, y_a, y_b, torch.tensor(lam_actual, device=x.device)


def train_model():
    # ========== 数据转换（含数据增强）==========
    data_transforms = transforms.Compose([
        transforms.Resize((16, 16)),
        transforms.RandomRotation(degrees=5),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.RandomPerspective(distortion_scale=0.1, p=0.3),
        transforms.ToTensor(),
    ])

    # ========== 数据集路径 ==========
    data_dir = '/home/tangcheng/liyuan/decode_datapageNet/dataset/复用60微米/train_dataset'
    
    # 使用分类Dataset
    dataset = ClassificationImageFolder(data_dir, transform=data_transforms)

    # 划分训练集和验证集
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    print(f"训练集: {len(train_dataset)}，验证集: {len(val_dataset)}")

    # 数据加载器
    batch_size = 128
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                              shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                            shuffle=False, num_workers=2, pin_memory=True)

    # ========== 设备 ==========
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ========== 初始化模型（分类版）==========
    model = VisionTransformerClassifier(
        img_size=16,
        patch_size=1,
        in_channels=1,      # RGB
        num_classes=256,    # 256分类
        embed_dim=192, #128
        depth=8, #6
        num_heads=6, #4
        mlp_ratio=4,
        dropout=0.1
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: ViT Classifier (16x16 RGB -> 256 classes)")
    print(f"Total parameters: {total_params:,}")

    # ========== 损失函数和优化器（分类版）==========
    criterion = nn.CrossEntropyLoss(label_smoothing=0.15)  # 分类交叉熵损失
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    
    # 学习率调度：CosineAnnealingWarmRestarts
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=50, T_mult=1, eta_min=1e-6
    )

    # ========== 训练参数 ==========
    num_epochs = 200

    # 关键修改：记录分类指标
    train_loss_history = []
    val_loss_history = []
    train_acc_history = []  # 训练准确率
    val_acc_history = []    # 验证准确率

    best_val_acc = 0.0      # 最佳验证准确率
    patience = 40
    patience_counter = 0
    base_lr = 1e-3
    warmup_epochs = 10

    # EMA (指数移动平均)
    ema = ModelEMA(model, decay=0.9999)

    # AMP (混合精度)
    scaler = torch.amp.GradScaler('cuda')

    # ========== 训练循环 ==========
    for epoch in range(num_epochs):
        # Warmup LR
        if epoch < warmup_epochs:
            for param_group in optimizer.param_groups:
                param_group['lr'] = base_lr * (epoch + 1) / warmup_epochs

        # 训练阶段
        model.train()
        train_running_loss = 0.0
        train_correct = 0     # 正确预测数
        train_total = 0       # 总样本数

        for inputs, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # CutMix augmentation
            inputs, labels_a, labels_b, lam = cutmix_data(inputs, labels)

            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                cls_logits, reg_value = model(inputs)
                ce_loss = lam * criterion(cls_logits, labels_a) + (1 - lam) * criterion(cls_logits, labels_b)
                mse_loss = F.mse_loss(reg_value.squeeze(), labels.float())
                loss = ce_loss + 0.05 * mse_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)

            # 统计准确率
            train_running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(cls_logits.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        train_epoch_loss = train_running_loss / train_total
        train_epoch_acc = train_correct / train_total  # 准确率
        train_loss_history.append(train_epoch_loss)
        train_acc_history.append(train_epoch_acc)

        # 验证阶段（使用 EMA 权重）
        model.eval()
        original_weights = ema.apply(model)
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                cls_logits, reg_value = model(inputs)
                loss = criterion(cls_logits, labels)

                val_running_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(cls_logits.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        ema.restore(model, original_weights)

        val_epoch_loss = val_running_loss / val_total
        val_epoch_acc = val_correct / val_total  # 验证准确率
        val_loss_history.append(val_epoch_loss)
        val_acc_history.append(val_epoch_acc)

        current_lr = optimizer.param_groups[0]['lr']
        if epoch >= warmup_epochs:
            scheduler.step()

        # 关键修改：打印准确率
        print(f"Epoch [{epoch+1:3d}/{num_epochs:3d}] | LR: {current_lr:.6f}")
        print(f"Train | Loss: {train_epoch_loss:.4f} | Acc: {train_epoch_acc:.4f} ({train_correct}/{train_total})")
        print(f"Val   | Loss: {val_epoch_loss:.4f} | Acc: {val_epoch_acc:.4f} ({val_correct}/{val_total})")
        print("-" * 60)

        # 保存最佳模型（基于准确率，使用 EMA 权重）
        if val_epoch_acc > best_val_acc:
            best_val_acc = val_epoch_acc
            patience_counter = 0
            best_model_path = '/home/tangcheng/liyuan/decode_datapageNet/transformer/vit_classifier_best.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': ema.ema,  # 保存 EMA 权重
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_epoch_acc,
            }, best_model_path)
            print(f"  -> 保存最佳模型 (Acc: {val_epoch_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping triggered at epoch {epoch+1}")
                break

    # 保存最终模型（EMA 权重）
    final_model_path = '/home/tangcheng/liyuan/decode_datapageNet/transformer/vit_classifier_final.pth'
    torch.save(ema.ema, final_model_path)
    print(f"\nTraining completed! Best Val Acc: {best_val_acc:.4f}")

    # ========== 绘制曲线（分类版）==========
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    epochs_range = range(1, len(train_loss_history) + 1)
    
    # Loss曲线
    ax1.plot(epochs_range, train_loss_history, label='Train Loss', color='#1f77b4', linewidth=2)
    ax1.plot(epochs_range, val_loss_history, label='Val Loss', color='#ff7f0e', linewidth=2, linestyle='--')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Cross Entropy Loss', fontsize=12)
    ax1.set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 准确率曲线（关键修改）
    ax2.plot(epochs_range, train_acc_history, label='Train Acc', color='#1f77b4', linewidth=2)
    ax2.plot(epochs_range, val_acc_history, label='Val Acc', color='#ff7f0e', linewidth=2, linestyle='--')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Training & Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1.05)  # 准确率范围0-1

    plt.tight_layout()
    curve_path = '/home/tangcheng/liyuan/decode_datapageNet/transformer/vit_classifier_curves.png'
    plt.savefig(curve_path, dpi=300, bbox_inches='tight')
    print(f"Curves saved to: {curve_path}")
    plt.show()


if __name__ == '__main__':
    train_model()