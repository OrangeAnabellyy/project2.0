import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
import scipy.io as sio
import numpy as np
import pickle
import shutil


# ==================== Transformer模型定义（与训练代码相同）====================

class PatchEmbed(nn.Module):
    def __init__(self, img_size=16, patch_size=2, in_channels=1, embed_dim=128):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, 
                              kernel_size=patch_size, stride=patch_size)
        
    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert embed_dim % num_heads == 0
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.dropout(x)
        return x


class MLP(nn.Module):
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
    def __init__(self, embed_dim, num_heads, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, int(embed_dim * mlp_ratio), dropout)
        
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer(nn.Module):
    """
    Vision Transformer for 16x16 grayscale image -> 256 classes (0-255)
    """
    def __init__(self, img_size=16, patch_size=2, in_channels=1, 
                 num_classes=256, embed_dim=128, depth=6, num_heads=4, 
                 mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches
        
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)
        
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self._init_weights()
        
    def _init_weights(self):
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        
    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed
        x = self.dropout(x)
        
        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)
        cls_output = x[:, 0]
        x = self.head(cls_output)
        return x


# ==================== 测试功能 ====================

def save_as_pkl(results, all_probabilities, all_logits, all_filenames,
                all_true_labels, all_pred_labels, accuracy, error_seq, pkl_path):
    """保存结果为pkl文件"""
    data = {
        'results': results,
        'probabilities': np.array(all_probabilities),
        'logits': np.array(all_logits),
        'filenames': all_filenames,
        'true_labels': all_true_labels,
        'pred_labels': all_pred_labels,
        'accuracy': accuracy,
        'error_seq': error_seq
    }
    with open(pkl_path, 'wb') as f:
        pickle.dump(data, f)
    print(f'字典已保存为 pickle 文件: {pkl_path}')


# 1. 加载模型和设备
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 初始化Transformer模型（参数必须与训练时一致）
model = VisionTransformer(
    img_size=16,
    patch_size=8,
    in_channels=1,
    num_classes=256,
    embed_dim=256,
    depth=3,
    num_heads=8,
    mlp_ratio=4,
    dropout=0.0  # 测试时关闭dropout
)

# 加载训练好的权重（自动处理checkpoint格式）
checkpoint_path = '/home/tangcheng/liyuan/decode_datapageNet/transformer/vit_classifier_final.pth'
checkpoint = torch.load(checkpoint_path, map_location=device)

if isinstance(checkpoint, dict):
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
        print(f"Validation accuracy: {checkpoint.get('val_acc', 'unknown'):.4f}")
    else:
        model.load_state_dict(checkpoint)
else:
    model.load_state_dict(checkpoint)

model.to(device)
model.eval()
print(f"模型加载完成，使用设备: {device}")
print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")


# 2. 数据预处理（关键修改：Resize改为16x16）
data_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((16, 16)),  # 改为16x16匹配Transformer输入
    transforms.ToTensor(),
])


# 3. 批量预测并计算准确度
def test_with_accuracy(test_folder, output_file=None, prob_output_file=None):
    """
    批量测试并计算准确度
    真实标签从文件名提取，格式为"前缀_标签.扩展名"（如00001_215.bmp中，215为真实标签）
    """
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp']
    total = 0
    correct = 0
    results = []  # 存储(文件名, 真实标签, 预测标签, 置信度, 是否正确)

    # 存储所有概率向量和相关信息的列表
    all_logits = []
    all_probabilities = []
    all_filenames = []
    all_true_labels = []
    all_pred_labels = []
    error_seq = []

    # 遍历文件夹中的所有图像文件
    for root, dirs, files in os.walk(test_folder):
        files.sort(key=lambda x: int(x.split('_')[0]) if x.split('_')[0].isdigit() else 0)
        for file in files:
            # 筛选图像文件
            ext = os.path.splitext(file)[1].lower()
            if ext in image_extensions:
                total += 1
                image_path = os.path.join(root, file)
                
                # 从文件名后缀提取真实标签
                filename_no_ext = os.path.splitext(file)[0]  # 去除扩展名，如"00001_215"
                label_parts = filename_no_ext.split('_')
                if len(label_parts) == 2 and label_parts[1].isdigit():
                    true_label = int(label_parts[1])  # 转换为整数标签
                else:
                    print(f"警告：文件 {file} 不符合'前缀_标签.扩展名'格式，跳过该文件")
                    continue
                
                try:
                    # 预测过程
                    image = Image.open(image_path).convert('RGB')
                    image_tensor = data_transform(image).unsqueeze(0).to(device)
                    
                    with torch.no_grad():
                        outputs = model(image_tensor)  # [1, 256]
                        _, predicted = torch.max(outputs, 1)
                        probabilities = F.softmax(outputs[0], dim=0)
                        confidence = probabilities[predicted[0]].item()
                    
                    pred_label = predicted.item()
                    is_correct = (pred_label == true_label)
                    if is_correct:
                        correct += 1
                    
                    results.append((file, true_label, pred_label, confidence, is_correct))
                    print(f"[{total}] {file} - 真实: {true_label}, 预测: {pred_label}, "
                          f"置信度: {confidence:.4f}, {'正确' if is_correct else '错误'}")

                    # 保存logits和概率
                    logits_vector = outputs[0].cpu().numpy()
                    all_logits.append(logits_vector)
                    prob_vector = probabilities.cpu().numpy()
                    all_probabilities.append(prob_vector)
                    all_filenames.append(file)
                    all_true_labels.append(true_label)
                    all_pred_labels.append(pred_label)

                except Exception as e:
                    print(f"处理 {file} 出错: {str(e)}")

    # 计算并输出准确度
    if total > 0:
        accuracy = correct / total * 100
        print(f"\n测试总结: 共 {total} 张图像, 正确 {correct} 张, 准确度: {accuracy:.2f}%")
        
        # 保存详细结果到CSV
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write("文件名,真实标签,预测标签,置信度,是否正确\n")
                for item in results:
                    f.write(f"{item[0]},{item[1]},{item[2]},{item[3]:.6f},{item[4]}\n")
            print(f"详细结果已保存到 {output_file}")

        # 保存概率向量到.mat文件
        if prob_output_file and len(all_probabilities) > 0:
            prob_matrix = np.array(all_probabilities)  # [n_samples, 256]
            logits_matrix = np.array(all_logits)
            filenames_array = np.array(all_filenames, dtype=object)
            true_labels_array = np.array(all_true_labels)
            pred_labels_array = np.array(all_pred_labels)
            
            mat_data = {
                'probabilities': prob_matrix,
                'logits': logits_matrix,
                'filenames': filenames_array,
                'true_labels': true_labels_array,
                'pred_labels': pred_labels_array,
                'accuracy': accuracy
            }
            
            sio.savemat(prob_output_file, mat_data)
            print(f"概率向量已保存到 {prob_output_file}")
            print(f"概率矩阵形状: {prob_matrix.shape}")

            error_seq = [i for i, (_, _, _, _, ok) in enumerate(results) if not ok]
            # 保存到.pickle文件
            pkl_path = '/home/tangcheng/liyuan/decode_datapageNet/dataset/复用60微米/test_probabilities.pkl'
            save_as_pkl(results, all_probabilities, all_logits, all_filenames,
                       all_true_labels, all_pred_labels, accuracy, error_seq, pkl_path)
    else:
        print("未找到任何符合格式的图像文件")
        accuracy = 0

    return results, all_probabilities if 'all_probabilities' in locals() else None


# 4. 批量处理测试数据（分批次版本）
def test_with_accuracy_batch(test_folder, batch_size=57600, output_base=None, prob_base=None, error_folder=None):
    """分批次测试，适用于大数据集"""
    # 步骤1：收集所有有效文件
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp']
    all_valid_files = []
    print("正在扫描测试文件夹，收集有效图像...")
    
    for root, dirs, files in os.walk(test_folder):
        files.sort(key=lambda x: int(x.split('_')[0]) if x.split('_')[0].isdigit() else 0)
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in image_extensions:
                filename_no_ext = os.path.splitext(file)[0]
                label_parts = filename_no_ext.split('_')
                if len(label_parts) == 2 and label_parts[1].isdigit():
                    all_valid_files.append(os.path.join(root, file))
                else:
                    print(f"跳过格式错误文件：{file}")
    
    total_files = len(all_valid_files)
    if total_files == 0:
        print("未找到任何有效图像文件，终止测试！")
        return
    print(f"共收集到 {total_files} 个有效图像文件")
    
    # 步骤2：计算批次数量
    num_batches = (total_files + batch_size - 1) // batch_size
    print(f"开始分批次测试，共 {num_batches} 批，每批 {batch_size} 张")
    
    # 步骤3：逐批处理
    for batch_idx in range(num_batches):
        batch_num = batch_idx + 1
        print(f"\n========== 处理第 {batch_num}/{num_batches} 批 ==========")
        
        start = batch_idx * batch_size
        end = min(start + batch_size, total_files)
        batch_files = all_valid_files[start:end]
        print(f"第{batch_num}批文件范围：{start+1} - {end}（共 {len(batch_files)} 张）")
        
        # 初始化批次统计变量
        total, correct = 0, 0
        results = []
        all_probabilities = []
        all_logits = []
        all_filenames = []
        all_true_labels = []
        all_pred_labels = []
        
        # 创建批次错误图像保存目录
        batch_error_folder = None
        if error_folder:
            batch_error_folder = os.path.join(error_folder, f"batch{batch_num}")
            os.makedirs(batch_error_folder, exist_ok=True)
        
        # 处理当前批次的每个文件
        for file_path in batch_files:
            total += 1
            file = os.path.basename(file_path)
            filename_no_ext = os.path.splitext(file)[0]
            label_parts = filename_no_ext.split('_')
            true_label = int(label_parts[1])
            
            try:
                # 图像预处理与预测
                image = Image.open(file_path).convert('RGB')
                img_tensor = data_transform(image).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    outputs = model(img_tensor)
                    _, pred = torch.max(outputs, 1)
                    probs = F.softmax(outputs[0], dim=0)
                    confidence = probs[pred[0]].item()
                
                pred_label = pred.item()
                is_correct = (pred_label == true_label)
                if is_correct:
                    correct += 1
                
                # 保存错误图像
                if not is_correct and batch_error_folder:
                    ext = os.path.splitext(file)[1]
                    dst_name = f"{filename_no_ext}_true{true_label}_pred{pred_label}{ext}"
                    shutil.copy2(file_path, os.path.join(batch_error_folder, dst_name))
                
                # 收集结果
                results.append((file, true_label, pred_label, confidence, is_correct))
                all_probabilities.append(probs.cpu().numpy())
                all_logits.append(outputs[0].cpu().numpy())
                all_filenames.append(file)
                all_true_labels.append(true_label)
                all_pred_labels.append(pred_label)
                
                print(f"[{batch_num}批-{total}] {file} - 真实：{true_label} | "
                      f"预测：{pred_label} | 置信度：{confidence:.4f} | "
                      f"{'正确' if is_correct else '错误'}")
            
            except Exception as e:
                print(f"处理文件 {file} 出错：{str(e)}")
                continue
        
        # 步骤4：计算批次准确率并保存结果
        if total > 0:
            accuracy = (correct / total) * 100
            print(f"\n第{batch_num}批测试总结：共 {total} 张 | 正确 {correct} 张 | 准确率 {accuracy:.2f}%")
            
            # 生成带批次号的PKL路径
            pkl_base = '/home/tangcheng/liyuan/decode_datapageNet/vit_16x16_best.pth'
            pkl_dir = os.path.dirname(pkl_base)
            pkl_name = os.path.splitext(os.path.basename(pkl_base))[0]
            pkl_path = os.path.join(pkl_dir, f"{pkl_name}_{batch_num}.pkl")
            
            # 计算错误序列
            error_seq = [i for i, (_, _, _, _, ok) in enumerate(results) if not ok]
            
            # 保存PKL
            save_as_pkl(
                results,
                all_probabilities,
                all_logits,
                all_filenames,
                all_true_labels,
                all_pred_labels,
                accuracy,
                error_seq,
                pkl_path
            )
        else:
            print(f"第{batch_num}批无有效文件，跳过保存")
    
    print("\n所有批次测试完成！")


# 5. 执行测试
if __name__ == '__main__':
    # 请修改以下路径为实际路径
    test_folder = '/home/tangcheng/liyuan/decode_datapageNet/dataset/test_dataset乱序'  # 测试集路径
    error_folder = '/home/tangcheng/liyuan/decode_datapageNet/dataset/test_error'  # 错误结果路径
    output_csv = '/home/tangcheng/liyuan/decode_datapageNet/dataset/test_results.csv'  # CSV结果
    output_mat = '/home/tangcheng/liyuan/decode_datapageNet/dataset/test_probabilities.mat'  # MAT文件
    
    # 单批次测试
    test_with_accuracy(test_folder, output_csv, output_mat)
    
    # 如需分批次测试，请取消下面注释
    # test_with_accuracy_batch(test_folder, batch_size=57600, error_folder=error_folder)