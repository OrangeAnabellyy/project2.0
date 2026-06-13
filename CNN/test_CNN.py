import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import re
from collections import defaultdict
import numpy as np      
import pickle

class OptimizedNumberNet(nn.Module):
    """
    优化后的数字识别网络
    输入: 16x16 灰度图像
    输出: 0-255 的256分类
    """
    def __init__(self, num_classes=256):
        super(OptimizedNumberNet, self).__init__()
        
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
            nn.Dropout2d(0.25),           # 空间dropout
            
            # Block 2: 8x8 -> 8x8 -> 4x4
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),
            
            # Block 3: 4x4 -> 4x4 (深层特征)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.25),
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
        x = self.features(x)
        x = self.gap(x)      # 输出: [B, 128, 1, 1]
        x = self.classifier(x)
        return x

class TestDataset(Dataset):
    """自定义数据集，解析文件名中的label"""
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        
        # 支持的图像格式
        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp')
        
        # 遍历文件夹收集所有图像
        for filename in os.listdir(root_dir):
            if filename.lower().endswith(valid_extensions):
                # 使用正则表达式匹配 数字_数字 格式
                # 例如: 00001_081.png -> 编号=00001, label=81
                match = re.match(r'(\d+)_(\d+)', filename)
                if match:
                    idx = match.group(1)
                    label = int(match.group(2))  # 081 -> 81
                    filepath = os.path.join(root_dir, filename)
                    self.samples.append((filepath, label, filename))
        
        # 按编号排序
        self.samples.sort(key=lambda x: x[0])
        print(f"找到 {len(self.samples)} 个测试样本")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filepath, label, filename = self.samples[idx]
        image = Image.open(filepath).convert('L')  # 转为灰度图
        
        if self.transform:
            image = self.transform(image)
            
        return image, label, filename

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


def test_model():
    # ========== 配置参数 ==========
    # 测试集路径
    test_data_dir = '/home/tangcheng/liyuan/decode_datapageNet/dataset/复用60微米/test_dataset正序_20'  # 修改为您的测试集路径
    
    # 模型权重路径
    model_path = '/home/tangcheng/liyuan/decode_datapageNet/CNN/number_classifier_60微米1.0网络20输入.pth'
    
    pkl_path = '/home/tangcheng/liyuan/decode_datapageNet/CNN/test_results_256_256_5_60微米正序_输入20.pkl'
    # 输出结果保存路径（可选）
    result_save_path = '/home/tangcheng/liyuan/decode_datapageNet/CNN/test_results.txt'
    
    # ========== 数据预处理 ==========
    # 必须与训练时完全一致
    test_transforms = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((16, 16)),
        transforms.ToTensor(),
        # 注意：如果训练时使用了Normalize，这里也要加
        # transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    # ========== 加载数据 ==========
    test_dataset = TestDataset(test_data_dir, transform=test_transforms)
    test_loader = DataLoader(
        test_dataset, 
        batch_size=64, 
        shuffle=False,  # 测试时不需要打乱
        num_workers=2
    )
    
    # ========== 加载模型 ==========
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = OptimizedNumberNet(num_classes=256).to(device)
    
    # 加载训练好的权重
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()
    print(f"成功加载模型: {model_path}")
    
    # ========== 开始测试 ==========
    correct = 0
    total = 0
    
    # 详细记录每个样本的结果
    correct_samples = []
    wrong_samples = []

    # 新增：收集用于保存到pkl的数据
    all_probabilities = []   # 存储所有样本的预测概率
    all_logits = []          # 存储所有样本的logits
    all_filenames = []       # 存储所有文件名
    all_true_labels = []     # 存储所有真实标签
    all_pred_labels = []     # 存储所有预测标签
    
    # 按类别统计（可选，用于分析哪些数字容易混淆）
    class_correct = defaultdict(int)
    class_total = defaultdict(int)
    
    print("\n开始测试...")
    
    with torch.no_grad():
        for batch_idx, (images, labels, filenames) in enumerate(test_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)  # 获取概率分布
            _, predicted = torch.max(outputs.data, 1)
            
            # 统计总体准确率
            total += labels.size(0)
            batch_correct = (predicted == labels).sum().item()
            correct += batch_correct
            
            # 将GPU数据移到CPU并转为numpy，以便保存
            probs_np = probabilities.cpu().numpy()
            logits_np = outputs.cpu().numpy()
            pred_np = predicted.cpu().numpy()
            labels_np = labels.cpu().numpy()
            
            # 收集数据用于pkl保存
            all_probabilities.extend(probs_np)
            all_logits.extend(logits_np)
            all_filenames.extend(filenames)
            all_true_labels.extend(labels_np)
            all_pred_labels.extend(pred_np)

            # 详细记录每个样本
            for i in range(len(labels)):
                true_label = labels[i].item()
                pred_label = predicted[i].item()
                filename = filenames[i]
                
                # 按类别统计
                class_total[true_label] += 1
                if pred_label == true_label:
                    class_correct[true_label] += 1
                    correct_samples.append({
                        'filename': filename,
                        'true': true_label,
                        'pred': pred_label
                    })
                else:
                    wrong_samples.append({
                        'filename': filename,
                        'true': true_label,
                        'pred': pred_label
                    })
            
            # 打印进度
            if (batch_idx + 1) % 10 == 0 or batch_idx == len(test_loader) - 1:
                print(f"Batch [{batch_idx+1}/{len(test_loader)}] "
                      f"Processed: {(batch_idx+1)*images.size(0)}/{len(test_dataset)}")
    
    # ========== 计算并输出结果 ==========
    accuracy = 100 * correct / total if total > 0 else 0

    # 构建error_seq（错误序列，1表示错误，0表示正确）
    error_seq = [1 if pred != true else 0 
                 for pred, true in zip(all_pred_labels, all_true_labels)]
    
    # 构建results字典（汇总信息）
    results = {
        'total_samples': total,
        'correct': correct,
        'wrong': total - correct,
        'accuracy': accuracy,
        'num_classes': 256
    }
    
    print("\n" + "="*60)
    print("测试结果汇总")
    print("="*60)
    print(f"总样本数: {total}")
    print(f"正确预测: {correct}")
    print(f"错误预测: {total - correct}")
    print(f"总体准确率: {accuracy:.2f}%")
    print("="*60)
    
    # 输出错误样本详情（前20个）
    if wrong_samples:
        print(f"\n错误样本详情 (共{len(wrong_samples)}个，显示前20个):")
        print("-"*60)
        for i, sample in enumerate(wrong_samples[:20]):
            print(f"{i+1}. 文件: {sample['filename']:<20} "
                  f"真实标签: {sample['true']:>3d}  预测标签: {sample['pred']:>3d}")
        if len(wrong_samples) > 20:
            print(f"... 还有 {len(wrong_samples)-20} 个错误样本未显示")
    
    # 按类别统计准确率（显示准确率最低的10个类别）
    print("\n各类别准确率统计 (准确率最低的10个类别):")
    print("-"*60)
    class_accuracies = []
    for cls in sorted(class_total.keys()):
        cls_acc = 100 * class_correct[cls] / class_total[cls]
        class_accuracies.append((cls, cls_acc, class_total[cls]))
    
    # 按准确率排序
    class_accuracies.sort(key=lambda x: x[1])
    for cls, acc, count in class_accuracies[:10]:
        print(f"类别 {cls:>3d}: 准确率 {acc:>6.2f}% ({class_correct[cls]}/{count})")
    
    # ========== 保存结果为pkl文件 ==========
    save_as_pkl(
        results=results,
        all_probabilities=all_probabilities,
        all_logits=all_logits,
        all_filenames=all_filenames,
        all_true_labels=all_true_labels,
        all_pred_labels=all_pred_labels,
        accuracy=accuracy,
        error_seq=error_seq,
        pkl_path=pkl_path
    )
    
    # ========== 保存结果到文件 ==========
    if result_save_path:
        with open(result_save_path, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write("测试结果汇总\n")
            f.write("="*60 + "\n")
            f.write(f"总样本数: {total}\n")
            f.write(f"正确预测: {correct}\n")
            f.write(f"错误预测: {total - correct}\n")
            f.write(f"总体准确率: {accuracy:.2f}%\n")
            f.write("="*60 + "\n\n")
            
            f.write("错误样本列表:\n")
            f.write("-"*60 + "\n")
            for sample in wrong_samples:
                f.write(f"文件: {sample['filename']:<25} "
                       f"真实: {sample['true']:>3d}  预测: {sample['pred']:>3d}\n")
            
            f.write("\n各类别准确率:\n")
            f.write("-"*60 + "\n")
            for cls, acc, count in sorted(class_accuracies, key=lambda x: x[0]):
                f.write(f"类别 {cls:>3d}: {acc:>6.2f}% ({class_correct[cls]}/{count})\n")
        
        print(f"\n详细结果已保存到: {result_save_path}")
    
    return accuracy, wrong_samples


if __name__ == '__main__':
    test_model()