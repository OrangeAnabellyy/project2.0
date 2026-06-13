import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import re
import matplotlib.pyplot as plt
from collections import defaultdict
from train_new import VisionTransformerClassifier
import pickle
import numpy as np

# ==================== 测试数据集 ====================

class TestDataset(Dataset):
    """
    测试数据集：从文件名解析标签
    格式：00001_081.png -> 顺序号=00001, 标签=81
    """
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        
        valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff', '.webp')
        
        for filename in os.listdir(root_dir):
            if filename.lower().endswith(valid_extensions):
                match = re.match(r'(.+)_(\d+)', filename)
                if match:
                    seq_num = match.group(1)
                    label = int(match.group(2))
                    
                    if 0 <= label <= 255:
                        filepath = os.path.join(root_dir, filename)
                        self.samples.append({
                            'path': filepath,
                            'filename': filename,
                            'seq_num': seq_num,
                            'label': label
                        })
        
        self.samples.sort(key=lambda x: x['seq_num'])
        
        print(f"找到 {len(self.samples)} 个测试样本")
        if len(self.samples) > 0:
            print(f"标签范围: {min(s['label'] for s in self.samples)} - {max(s['label'] for s in self.samples)}")
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        img = Image.open(sample['path']).convert('L')
        
        if self.transform:
            img = self.transform(img)
            
        return img, sample['label'], sample['filename']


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

# ==================== 测试函数 ====================
def test_model():
    # ========== 配置参数 ==========
    test_data_dir = '/home/tangcheng/liyuan/decode_datapageNet/dataset/复用60微米/test_dataset正序'  # 修改为您的测试集路径
    model_path = '/home/tangcheng/liyuan/decode_datapageNet/transformer/vit_classifier_best_p2dim128dep6head4mlp4.pth'
    output_path = '/home/tangcheng/liyuan/decode_datapageNet/transformer/test_results.txt'
    pkl_path = '/home/tangcheng/liyuan/decode_datapageNet/transformer/test_results_256*256*5.pkl'
    # ========== 数据预处理 ==========
    test_transforms = transforms.Compose([
        transforms.Resize((16, 16)),
        transforms.ToTensor(),
    ])
    
    # ========== 加载测试数据 ==========
    test_dataset = TestDataset(test_data_dir, transform=test_transforms)
    
    if len(test_dataset) == 0:
        raise RuntimeError(f"未找到任何测试样本！请检查路径: {test_data_dir}")
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=128, 
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    # ========== 加载模型 ==========
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = VisionTransformerClassifier(
        img_size=16,
        patch_size=2,
        in_channels=1,
        num_classes=256,
        embed_dim=128,
        depth=6,
        num_heads=4,
        mlp_ratio=4,
        dropout=0.1
    ).to(device)
    
    # 加载训练好的权重
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"加载模型 epoch {checkpoint.get('epoch', 'unknown')}, "
              f"val_acc: {checkpoint.get('val_acc', 'unknown'):.4f}")
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    print(f"成功加载模型: {model_path}")
    
    all_probabilities = []  # 所有样本的预测概率分布
    all_logits = []         # 所有样本的原始logits
    all_filenames = []      # 所有文件名
    all_true_labels = []    # 所有真实标签
    all_pred_labels = []    # 所有预测标签
    error_seq = []          # 错误样本的序号

    # ========== 开始测试 ==========
    correct = 0
    total = 0
    
    correct_samples = []
    wrong_samples = []
    class_correct = defaultdict(int)
    class_total = defaultdict(int)
    
    print("\n开始测试...")
    
    with torch.no_grad():
        for batch_idx, (images, labels, filenames) in enumerate(test_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            outputs = model(images)

            probs = torch.softmax(outputs, dim=1)

            _, predicted = torch.max(outputs.data, 1)
            
            batch_correct = (predicted == labels).sum().item()
            correct += batch_correct
            total += labels.size(0)

            # 收集数据用于pkl保存
            all_logits.extend(outputs.cpu().numpy())           # 原始logits
            all_probabilities.extend(probs.cpu().numpy())      # 概率分布
            all_filenames.extend(filenames)                     # 文件名
            all_true_labels.extend(labels.cpu().numpy())        # 真实标签
            all_pred_labels.extend(predicted.cpu().numpy())     # 预测标签
            
            for i in range(len(labels)):
                true_label = labels[i].item()
                pred_label = predicted[i].item()
                filename = filenames[i]
                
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
                    # 记录错误样本的序号（全局序号）
                    global_idx = batch_idx * test_loader.batch_size + i
                    error_seq.append(global_idx)
            
            if (batch_idx + 1) % 10 == 0 or batch_idx == len(test_loader) - 1:
                print(f"Batch [{batch_idx+1}/{len(test_loader)}] "
                      f"Processed: {(batch_idx+1)*images.size(0)}/{len(test_dataset)}")
    
    # ========== 计算并输出结果 ==========
    accuracy = 100 * correct / total if total > 0 else 0
    
    # 构建error_seq（错误序列，1表示错误，0表示正确）
    error_seq = [1 if pred != true else 0 
                 for pred, true in zip(all_pred_labels, all_true_labels)]
                 
    # 构建results字典（用于pkl保存）
    results = {
        'total_samples': total,
        'correct': correct,
        'wrong': total - correct,
        'accuracy': accuracy,
        'wrong_samples': wrong_samples,
        'correct_samples': correct_samples,
        'class_correct': dict(class_correct),
        'class_total': dict(class_total)
    }

    print("\n" + "="*70)
    print("测试结果汇总")
    print("="*70)
    print(f"总样本数: {total}")
    print(f"正确预测: {correct}")
    print(f"错误预测: {total - correct}")
    print(f"总体准确率: {accuracy:.2f}%")
    print("="*70)
    
    # 错误样本详情
    if wrong_samples:
        print(f"\n错误样本详情 (共{len(wrong_samples)}个，显示前30个):")
        print("-"*70)
        print(f"{'序号':<6} {'文件名':<25} {'真实标签':<10} {'预测标签':<10} {'误差':<10}")
        print("-"*70)
        for i, sample in enumerate(wrong_samples[:30]):
            error = abs(sample['pred'] - sample['true'])
            print(f"{i+1:<6} {sample['filename']:<25} {sample['true']:<10} "
                  f"{sample['pred']:<10} {error:<10}")
        if len(wrong_samples) > 30:
            print(f"\n... 还有 {len(wrong_samples)-30} 个错误样本未显示")
    
    # 各类别准确率统计
    print("\n各类别准确率统计 (准确率最低的15个类别):")
    print("-"*70)
    print(f"{'类别':<8} {'准确率':<12} {'正确/总数':<15} {'样本数':<10}")
    print("-"*70)
    
    class_accuracies = []
    for cls in sorted(class_total.keys()):
        cls_acc = 100 * class_correct[cls] / class_total[cls]
        class_accuracies.append((cls, cls_acc, class_correct[cls], class_total[cls]))
    
    class_accuracies.sort(key=lambda x: x[1])
    for cls, acc, corr, tot in class_accuracies[:15]:
        print(f"{cls:<8} {acc:>6.2f}%      {corr}/{tot:<15} {tot:<10}")
    
    print("\n准确率最高的5个类别（参考）:")
    print("-"*70)
    for cls, acc, corr, tot in class_accuracies[-5:]:
        print(f"{cls:<8} {acc:>6.2f}%      {corr}/{tot:<15} {tot:<10}")
    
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

    # # ========== 保存结果 ==========
    # with open(output_path, 'w', encoding='utf-8') as f:
    #     f.write("="*70 + "\n")
    #     f.write("测试结果汇总\n")
    #     f.write("="*70 + "\n")
    #     f.write(f"测试集路径: {test_data_dir}\n")
    #     f.write(f"模型路径: {model_path}\n")
    #     f.write(f"总样本数: {total}\n")
    #     f.write(f"正确预测: {correct}\n")
    #     f.write(f"错误预测: {total - correct}\n")
    #     f.write(f"总体准确率: {accuracy:.2f}%\n")
    #     f.write("="*70 + "\n\n")
        
    #     f.write("错误样本列表:\n")
    #     f.write("-"*70 + "\n")
    #     f.write(f"{'序号':<8} {'文件名':<30} {'真实':<8} {'预测':<8} {'误差':<8}\n")
    #     f.write("-"*70 + "\n")
    #     for i, sample in enumerate(wrong_samples):
    #         error = abs(sample['pred'] - sample['true'])
    #         f.write(f"{i+1:<8} {sample['filename']:<30} {sample['true']:<8} "
    #                f"{sample['pred']:<8} {error:<8}\n")
        
    #     f.write("\n\n各类别准确率（完整）:\n")
    #     f.write("-"*70 + "\n")
    #     f.write(f"{'类别':<8} {'准确率':<12} {'正确数':<10} {'总数':<10}\n")
    #     f.write("-"*70 + "\n")
    #     for cls, acc, corr, tot in sorted(class_accuracies, key=lambda x: x[0]):
    #         f.write(f"{cls:<8} {acc:>6.2f}%      {corr:<10} {tot:<10}\n")
    
    # print(f"\n详细结果已保存到: {output_path}")
    
    # # 可视化
    # if len(class_total) > 0:
    #     plot_confusion_analysis(wrong_samples, correct_samples, output_path.replace('.txt', '_analysis.png'))
    
    # return accuracy, wrong_samples


# def plot_confusion_analysis(wrong_samples, correct_samples, save_path):
#     """绘制错误分析图表"""
#     try:
#         fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
#         ax1 = axes[0]
#         errors = [s['pred'] - s['true'] for s in wrong_samples]
#         if errors:
#             ax1.hist(errors, bins=50, color='coral', edgecolor='black', alpha=0.7)
#             ax1.set_xlabel('Prediction - True Label', fontsize=12)
#             ax1.set_ylabel('Count', fontsize=12)
#             ax1.set_title('Error Distribution (Wrong Predictions)', fontsize=14, fontweight='bold')
#             ax1.grid(True, alpha=0.3)
#             ax1.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Perfect Prediction')
#             ax1.legend()
        
#         ax2 = axes[1]
#         wrong_by_true = defaultdict(int)
#         for s in wrong_samples:
#             wrong_by_true[s['true']] += 1
        
#         if wrong_by_true:
#             labels = list(wrong_by_true.keys())
#             counts = list(wrong_by_true.values())
#             sorted_items = sorted(zip(labels, counts), key=lambda x: x[1], reverse=True)[:20]
#             labels, counts = zip(*sorted_items)
            
#             ax2.bar(range(len(labels)), counts, color='skyblue', edgecolor='black')
#             ax2.set_xticks(range(len(labels)))
#             ax2.set_xticklabels(labels, rotation=45, ha='right')
#             ax2.set_xlabel('True Label', fontsize=12)
#             ax2.set_ylabel('Error Count', fontsize=12)
#             ax2.set_title('Top 20 Labels with Most Errors', fontsize=14, fontweight='bold')
#             ax2.grid(True, alpha=0.3, axis='y')
        
#         plt.tight_layout()
#         plt.savefig(save_path, dpi=300, bbox_inches='tight')
#         print(f"错误分析图已保存: {save_path}")
#         plt.close()
#     except Exception as e:
#         print(f"绘图失败: {e}")


if __name__ == '__main__':
    test_model()