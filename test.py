import torch
from torchvision import transforms
from PIL import Image
import os
import scipy.io as sio
from train import NumberNet
import numpy as np
import pickle
import os
import shutil

#256概率保存
def save_as_pkl(results, all_probabilities, all_logits, all_filenames,
                all_true_labels, all_pred_labels, accuracy, error_seq, pkl_path):
    data = {
        'results': results,                    # 列表，每项(文件名,真实,预测,置信度,是否正确)
        'probabilities': np.array(all_probabilities),  # shape=[n,256]
        'logits':np.array(all_logits),
        'filenames': all_filenames,            # 列表
        'true_labels': all_true_labels,        # 列表
        'pred_labels': all_pred_labels,        # 列表
        'accuracy': accuracy,                   # float
        'error_seq': error_seq
    }
    with open(pkl_path, 'wb') as f:
        pickle.dump(data, f)
    print(f'字典已保存为 pickle 文件: {pkl_path}')

# 1. 加载模型
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = NumberNet(num_classes=256)
model.load_state_dict(torch.load(
    '/home/tangcheng/liyuan/decode_datapageNet/number_classifier.pth',
    map_location=device
))
model.to(device)
model.eval()

# 2. 数据预处理
data_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Resize((32,32)),
    # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    # transforms.Normalize(mean=[0.5], std=[0.5])
])

# 3. 批量预测并计算准确度（适配"前缀_标签.扩展名"格式，如00001_215.bmp）
def test_with_accuracy(test_folder, output_file=None, prob_output_file=None): #, error_folder=None
    """
    批量测试并计算准确度
    真实标签从文件名提取，格式为"前缀_标签.扩展名"（如00001_215.bmp中，215为真实标签）
    """
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp']
    total = 0
    correct = 0
    results = []  # 存储(文件名, 真实标签, 预测标签, 置信度, 是否正确)

    # 新增：存储所有概率向量和相关信息的列表
    all_logits = []         # 存储所有图像的256维原始logits
    all_probabilities = []  # 存储所有图像的256维概率向量
    all_filenames = []      # 存储对应的文件名
    all_true_labels = []    # 存储真实标签
    all_pred_labels = []    # 存储预测标签
    error_seq = []

    # 遍历文件夹中的所有图像文件
    for root, dirs, files in os.walk(test_folder):
        files.sort(key=lambda x: int(x.split('_')[0]))   # 按前缀数字排序
        for file in files:
            # 筛选图像文件
            ext = os.path.splitext(file)[1].lower()
            if ext in image_extensions:
                total += 1
                image_path = os.path.join(root, file)
                
                # --------------------------
                # 关键修改：从文件名后缀提取真实标签
                # --------------------------
                filename_no_ext = os.path.splitext(file)[0]  # 去除扩展名，如"00001_215"
                # 按"_"分割，取第二部分作为真实标签（如"00001_215" → ["00001", "215"] → 取"215"）
                label_parts = filename_no_ext.split('_')
                if len(label_parts) == 2 and label_parts[1].isdigit():
                    true_label = int(label_parts[1])  # 转换为整数标签
                else:
                    print(f"警告：文件 {file} 不符合'前缀_标签.扩展名'格式，跳过该文件")
                    continue  # 跳过格式不正确的文件
                
                try:
                    # 预测过程
                    image = Image.open(image_path).convert('RGB')
                    image_tensor = data_transform(image).unsqueeze(0).to(device)
                    
                    with torch.no_grad():
                        outputs = model(image_tensor)
                        _, predicted = torch.max(outputs, 1)
                        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
                        confidence = probabilities[predicted[0]].item()
                    
                    pred_label = predicted.item()
                    is_correct = (pred_label == true_label)
                    if is_correct:
                        correct += 1
                    
                    # 保存错误图像
                    if not is_correct and error_folder:
                        src_path = os.path.abspath(image_path)
                        dst_name = f"{filename_no_ext}_true{true_label}_pred{pred_label}{ext}"
                        dst_path = os.path.join(error_folder, dst_name)
                        try:
                            import shutil
                            shutil.copy2(src_path, dst_path)
                            print(f"错误图像已保存: {dst_path}")
                        except Exception as e:
                            (f"保存错误图像失败: {str(e)}")

                    results.append((file, true_label, pred_label, confidence, is_correct))
                    print(f"[{total}] {file} - 真实: {true_label}, 预测: {pred_label}, 置信度: {confidence:.4f}, {'正确' if is_correct else '错误'}")

                    logits_vector = outputs[0].cpu().numpy()
                    all_logits.append(logits_vector)
                    
                    # 新增：保存概率向量和相关信息
                    prob_vector = probabilities.cpu().numpy()  # 转换为numpy数组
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

        # 新增：保存概率向量到.mat文件
        if prob_output_file and len(all_probabilities) > 0:
            # 将列表转换为numpy数组
            prob_matrix = np.array(all_probabilities)  # 形状为 [n_samples, 256]
            logits_matrix = np.array(all_logits)
            filenames_array = np.array(all_filenames, dtype=object)
            true_labels_array = np.array(all_true_labels)
            pred_labels_array = np.array(all_pred_labels)
            
            # 创建字典用于保存到.mat文件
            mat_data = {
                'probabilities': prob_matrix,      # 概率矩阵
                'logits': logits_matrix,
                'filenames': filenames_array,      # 文件名数组
                'true_labels': true_labels_array,  # 真实标签数组
                'pred_labels': pred_labels_array,  # 预测标签数组
                'accuracy': accuracy               # 准确率
            }
            
            # 保存到.mat文件
            sio.savemat(prob_output_file, mat_data)
            print(f"概率向量已保存到 {prob_output_file}")
            print(f"概率矩阵形状: {prob_matrix.shape}")  # 应该是 [n_samples, 256]

            error_seq = [i for i, (_, _, _, _, ok) in enumerate(results) if not ok]
            # 保存到.pickle文件
            pkl_path = '/home/tangcheng/liyuan/decode_datapageNet/dataset_复用/test_probabilities180_320_1.pkl'
            save_as_pkl(results, all_probabilities, all_logits, all_filenames,all_true_labels, all_pred_labels, accuracy, error_seq, pkl_path)
    else:
        print("未找到任何符合格式的图像文件")

    return results, all_probabilities if 'all_probabilities' in locals() else None

#批量处理测试数据
def test_with_accuracy_batch(test_folder, batch_size=57600, output_base=None, prob_base=None, error_folder=None):
    # 步骤1：收集所有有效文件
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp']
    all_valid_files = []
    print("🔍 正在扫描测试文件夹，收集有效图像...")
    
    for root, dirs, files in os.walk(test_folder):
        # 按文件名前缀数字排序
        files.sort(key=lambda x: int(x.split('_')[0]) if x.split('_')[0].isdigit() else 0)
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in image_extensions:
                # 检查文件名格式：前缀_标签.扩展名
                filename_no_ext = os.path.splitext(file)[0]
                label_parts = filename_no_ext.split('_')
                if len(label_parts) == 2 and label_parts[1].isdigit():
                    all_valid_files.append(os.path.join(root, file))
                else:
                    print(f"⚠️ 跳过格式错误文件：{file}")
    
    total_files = len(all_valid_files)
    if total_files == 0:
        print("❌ 未找到任何有效图像文件，终止测试！")
        return
    print(f"✅ 共收集到 {total_files} 个有效图像文件")
    
    # 步骤2：计算批次数量（向上取整）
    num_batches = (total_files + batch_size - 1) // batch_size
    print(f"📦 开始分批次测试，共 {num_batches} 批，每批 {batch_size} 张")
    
    # 步骤3：逐批处理
    for batch_idx in range(num_batches):
        batch_num = batch_idx + 1  # 1-based批次号
        print(f"\n========== 处理第 {batch_num}/{num_batches} 批 ==========")
        
        # 计算当前批次的文件范围
        start = batch_idx * batch_size
        end = min(start + batch_size, total_files)
        batch_files = all_valid_files[start:end]
        print(f"📄 第{batch_num}批文件范围：{start+1} - {end}（共 {len(batch_files)} 张）")
        
        # 初始化批次统计变量
        total, correct = 0, 0
        results = []
        all_probabilities = []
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
                    probs = torch.nn.functional.softmax(outputs[0], dim=0)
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
                all_filenames.append(file)
                all_true_labels.append(true_label)
                all_pred_labels.append(pred_label)
                
                print(f"[{batch_num}批-{total}] {file} - 真实：{true_label} | 预测：{pred_label} | 置信度：{confidence:.4f} | {'✅' if is_correct else '❌'}")
            
            except Exception as e:
                print(f"❌ 处理文件 {file} 出错：{str(e)}")
                continue
        
        # 步骤4：计算批次准确率并保存结果
        if total > 0:
            accuracy = (correct / total) * 100
            print(f"\n📊 第{batch_num}批测试总结：共 {total} 张 | 正确 {correct} 张 | 准确率 {accuracy:.2f}%")
            
            # # 保存CSV
            # if output_base:
            #     csv_path = output_base.replace('.csv', f'_batch{batch_num}.csv')
            #     with open(csv_path, 'w', encoding='utf-8') as f:
            #         f.write("文件名,真实标签,预测标签,置信度,是否正确\n")
            #         for item in results:
            #             f.write(f"{item[0]},{item[1]},{item[2]},{item[3]:.6f},{item[4]}\n")
            #     print(f"💾 第{batch_num}批CSV已保存：{csv_path}")
            
            # # 保存MAT
            # if prob_base and all_probabilities:
            #     mat_path = prob_base.replace('.mat', f'_batch{batch_num}.mat')
            #     prob_matrix = np.array(all_probabilities)
            #     mat_data = {
            #         'probabilities': prob_matrix,
            #         'filenames': np.array(all_filenames, dtype=object),
            #         'true_labels': np.array(all_true_labels),
            #         'pred_labels': np.array(all_pred_labels),
            #         'accuracy': accuracy
            #     }
            #     sio.savemat(mat_path, mat_data)
            #     print(f"💾 第{batch_num}批MAT已保存：{mat_path}")
            
            # 3. 生成带批次号的PKL路径（核心：提前整合批次号，避免函数参数不匹配）
            pkl_base = '/home/tangcheng/liyuan/decode_datapageNet/dataset_复用/纠错网络输入特征矩阵/test_probabilities180_320_5.pkl'
            pkl_dir = os.path.dirname(pkl_base)
            pkl_name = os.path.splitext(os.path.basename(pkl_base))[0]
            pkl_path = os.path.join(pkl_dir, f"{pkl_name}_batch{batch_num}.pkl")
            
            # 计算错误序列
            error_seq = [i for i, (_, _, _, _, ok) in enumerate(results) if not ok]
            
            # ========== 调用save_as_pkl：仅传8个参数，彻底匹配 ==========
            save_as_pkl(
                results,
                all_probabilities,
                all_filenames,
                all_true_labels,
                all_pred_labels,
                accuracy,
                error_seq,
                pkl_path  # 传入带批次号的完整路径，函数内无需再处理
            )
        else:
            print(f"⚠️ 第{batch_num}批无有效文件，跳过保存")
    
    print("\n🎉 所有批次测试完成！")



# 4. 执行测试
if __name__ == '__main__':
    test_folder = '/home/tangcheng/liyuan/decode_datapageNet/dataset_复用/test_image180_320'  # 测试集路径
    error_folder = '/home/tangcheng/liyuan/decode_datapageNet/dataset_复用/test_error'  #错误结果路径
    output_csv = '/home/tangcheng/liyuan/decode_datapageNet/dataset_复用/test_results.csv'  # 结果保存路径
    output_mat = '/home/tangcheng/liyuan/decode_datapageNet/dataset_复用/test_probabilities.mat'
    test_with_accuracy(test_folder, output_csv, output_mat) #, error_folder
    
    # # 执行分批次测试（每批57600张）
    # test_with_accuracy_batch(
    #     test_folder=test_folder,
    #     batch_size=57600,  # 每批处理57600张
    #     # output_base=output_csv_base,
    #     # prob_base=output_mat_base,
    #     error_folder=error_folder
    # )

# import torch, torch.nn as nn
# from torch.utils.data import DataLoader, Dataset
# from torchvision import transforms
# import numpy as np
# import matplotlib.pyplot as plt
# import os
# from PIL import Image
# import pandas as pd
# import re

# # -------------------- 加载训练好的模型（与训练代码一致） --------------------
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

# # -------------------- 自定义Dataset（从文件名提取标签） --------------------
# class CustomLabelDataset(Dataset):
#     """
#     自定义数据集：从图像文件名提取真实标签（格式：编号_标签.bmp，如000001_135.bmp）
#     """
#     def __init__(self, data_dir, transform=None):
#         self.data_dir = data_dir
#         self.transform = transform
#         self.image_paths = self._get_image_paths()  # 所有图像路径
#         self.labels = self._extract_labels()  # 从文件名提取的真实标签

#     def _get_image_paths(self):
#         """获取文件夹中所有.bmp图像路径"""
#         image_ext = ['.bmp']
#         paths = []
#         for filename in os.listdir(self.data_dir):
#             if os.path.splitext(filename)[1].lower() in image_ext:
#                 paths.append(os.path.join(self.data_dir, filename))
#         return paths

#     def _extract_labels(self):
#         """从文件名提取标签（格式：xxx_标签.bmp → 标签）"""
#         labels = []
#         for path in self.image_paths:
#             filename = os.path.basename(path)
#             # 用正则表达式提取下划线和.bmp之间的数字（标签）
#             match = re.search(r'_(\d+)\.bmp', filename, re.IGNORECASE)
#             if not match:
#                 raise ValueError(f"文件名格式错误：{filename}，请遵循「编号_标签.bmp」格式")
#             label = int(match.group(1))
#             labels.append(label)
#         return labels

#     def __len__(self):
#         return len(self.image_paths)

#     def __getitem__(self, idx):
#         # 加载图像
#         image_path = self.image_paths[idx]
#         image = Image.open(image_path).convert('L')  # 直接转为灰度图（1通道）
        
#         # 提取标签
#         label = self.labels[idx]
        
#         # 数据预处理
#         if self.transform:
#             image = self.transform(image)
        
#         return image, label

# # -------------------- 数据预处理（与训练代码完全一致） --------------------
# def get_transform():
#     return transforms.Compose([
#         transforms.ToTensor(),  # 已在Dataset中转为灰度图，无需重复Grayscale
#         transforms.Normalize([0.5], [0.5])
#     ])

# # -------------------- 批量测试（测试集整体评估） --------------------
# def batch_test(model_path, test_data_dir, acc_threshold=1.0, batch_size=64, save_report=True):
#     """
#     批量测试测试集，从文件名提取真实标签
#     :param model_path: 训练好的模型路径
#     :param test_data_dir: 测试集目录（单文件夹，所有图像在此目录下）
#     :param acc_threshold: 准确率误差阈值
#     :param batch_size: 测试批次大小
#     :param save_report: 是否保存测试报告（CSV格式）
#     :return: 测试指标字典
#     """
#     # 设备配置
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     print(f'使用设备：{device}')

#     # 加载模型
#     model = Top5WeightedNet().to(device)
#     model.load_state_dict(torch.load(model_path, map_location=device))
#     model.eval()
#     print(f'成功加载模型：{model_path}')

#     # 加载测试集（自定义Dataset，从文件名提取标签）
#     transform = get_transform()
#     test_dataset = CustomLabelDataset(test_data_dir, transform=transform)
#     test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
#     print(f'测试集样本数：{len(test_dataset)}')

#     # 统计变量
#     total_samples = 0
#     top5_correct = 0  # Top-5 包含准确率
#     weighted_correct = 0  # 加权预测准确率
#     total_mse = 0.0  # 均方误差
#     total_mae = 0.0  # 平均绝对误差
#     all_true = []  # 所有真实值
#     all_pred = []  # 所有预测值
#     all_error = []  # 所有误差
#     all_image_names = [os.path.basename(path) for path in test_dataset.image_paths]  # 图像文件名

#     with torch.no_grad():
#         for batch_idx, (x, y) in enumerate(test_loader):
#             x, y = x.to(device), y.to(device)
#             batch_size = x.size(0)
#             total_samples += batch_size

#             # 模型预测（推理模式）
#             weighted_pred = model(x, is_infer=True)

#             # 同时获取 Top-5 信息（用于计算 Top-5 准确率）
#             top5_classes, _, _ = model(x)  # 非推理模式，返回3个值

#             # 统计指标
#             # 1. Top-5 包含准确率
#             is_top5 = (top5_classes == y.view(-1, 1)).any(dim=1)
#             top5_correct += is_top5.sum().item()

#             # 2. 加权预测准确率
#             error = torch.abs(weighted_pred - y.float())
#             is_correct = (error <= acc_threshold)
#             weighted_correct += is_correct.sum().item()

#             # 3. MSE 和 MAE
#             total_mse += torch.sum(error ** 2).item()
#             total_mae += torch.sum(error).item()

#             # 保存所有结果（用于后续可视化和报告）
#             all_true.extend(y.cpu().numpy())
#             all_pred.extend(weighted_pred.cpu().numpy())
#             all_error.extend(error.cpu().numpy())

#             # 打印进度
#             if (batch_idx + 1) % 5 == 0:
#                 print(f'测试批次：{batch_idx+1}/{len(test_loader)}，累计样本：{total_samples}/{len(test_dataset)}')

#     # 计算最终指标
#     top5_acc = top5_correct / total_samples
#     weighted_acc = weighted_correct / total_samples
#     avg_mse = total_mse / total_samples
#     avg_mae = total_mae / total_samples
#     std_error = np.std(all_error)  # 误差标准差（稳定性指标）

#     # 输出测试报告
#     print('\n' + '='*60)
#     print('批量测试报告（误差阈值={}）'.format(acc_threshold))
#     print('='*60)
#     print(f'Top-5 包含准确率：{top5_acc:.4f} ({top5_correct}/{total_samples})')
#     print(f'加权预测准确率：{weighted_acc:.4f} ({weighted_correct}/{total_samples})')
#     print(f'平均绝对误差（MAE）：{avg_mae:.4f}')
#     print(f'均方误差（MSE）：{avg_mse:.4f}')
#     print(f'误差标准差：{std_error:.4f}')
#     print('='*60)

#     # 保存测试报告（CSV格式，包含文件名、真实值、预测值等）
#     if save_report:
#         report_df = pd.DataFrame({
#             '图像文件名': all_image_names,
#             '真实标签': all_true,
#             '加权预测值': [round(p, 2) for p in all_pred],
#             '绝对误差': [round(e, 2) for e in all_error],
#             'Top-5包含正确标签': [bool(is_top5[i]) for i in range(len(all_true))],
#             '加权预测正确（误差≤{}）'.format(acc_threshold): [bool(error[i] <= acc_threshold) for i in range(len(all_true))]
#         })
#         report_path = 'test_report.csv'
#         report_df.to_csv(report_path, index=False, encoding='utf-8-sig')  # 支持中文文件名
#         print(f'测试报告已保存至：{report_path}')

#     # 可视化结果
#     visualize_test_results(all_true, all_pred, all_error)

#     # 返回指标字典
#     test_metrics = {
#         'top5_acc': top5_acc,
#         'weighted_acc': weighted_acc,
#         'avg_mae': avg_mae,
#         'avg_mse': avg_mse,
#         'std_error': std_error,
#         'total_samples': total_samples
#     }
#     return test_metrics

# # -------------------- 单张图片测试（快速验证单张图片） --------------------
# def single_image_test(model_path, image_path, acc_threshold=1.0):
#     """
#     单张图片测试，从文件名提取真实标签
#     :param model_path: 训练好的模型路径
#     :param image_path: 单张图片路径（格式：编号_标签.bmp）
#     :param acc_threshold: 准确率误差阈值
#     """
#     # 设备配置
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#     # 加载模型
#     model = Top5WeightedNet().to(device)
#     model.load_state_dict(torch.load(model_path, map_location=device))
#     model.eval()

#     # 从文件名提取真实标签
#     filename = os.path.basename(image_path)
#     match = re.search(r'_(\d+)\.bmp', filename, re.IGNORECASE)
#     if not match:
#         raise ValueError(f"文件名格式错误：{filename}，请遵循「编号_标签.bmp」格式")
#     true_label = int(match.group(1))

#     # 加载并预处理图片
#     transform = get_transform()
#     image = Image.open(image_path).convert('L')  # 转为灰度图
#     image_tensor = transform(image).unsqueeze(0).to(device)  # [1,1,H,W]

#     # 模型预测
#     with torch.no_grad():
#         weighted_pred = model(image_tensor, is_infer=True).item()  # 加权预测值
#         top5_classes, norm_weights, logits = model(image_tensor)  # Top-5信息

#     # 解析结果
#     top5_classes = top5_classes.squeeze(0).cpu().numpy()  # [5] Top-5类别索引
#     top5_weights = norm_weights.squeeze(0).cpu().numpy()  # [5] 对应权重（归一化）
#     top5_probs = torch.softmax(logits, dim=1).squeeze(0)[top5_classes].cpu().numpy()  # [5] Top-5概率
#     error = abs(weighted_pred - true_label)
#     is_correct = error <= acc_threshold

#     # 输出结果
#     print('\n' + '='*60)
#     print(f'单张图片测试：{image_path}')
#     print('='*60)
#     print(f'真实标签：{true_label}')
#     print(f'加权预测值：{weighted_pred:.2f}')
#     print(f'绝对误差：{error:.2f}')
#     print(f'预测结果：{"正确" if is_correct else "错误"}（误差阈值={acc_threshold}）')
#     print(f'\nTop-5 类别 + 权重 + 概率：')
#     for i in range(5):
#         print(f'  第{i+1}名：类别={top5_classes[i]}, 权重={top5_weights[i]:.4f}, 概率={top5_probs[i]:.4f}')

#     # 显示图片
#     plt.figure(figsize=(6, 6))
#     plt.imshow(image, cmap='gray')
#     plt.title(f'True: {true_label} | Pred: {weighted_pred:.2f} | Error: {error:.2f}', fontsize=12)
#     plt.axis('off')
#     plt.show()

# # -------------------- 测试结果可视化 --------------------
# def visualize_test_results(all_true, all_pred, all_error):
#     """
#     可视化测试结果：真实值vs预测值散点图、误差分布直方图
#     """
#     plt.figure(figsize=(12, 5))

#     # 1. 真实值vs预测值散点图
#     plt.subplot(1, 2, 1)
#     plt.scatter(all_true, all_pred, alpha=0.5, s=10)
#     # 添加理想预测线（y=x）
#     min_val = min(min(all_true), min(all_pred))
#     max_val = max(max(all_true), max(all_pred))
#     plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Ideal Prediction (y=x)')
#     plt.xlabel('True Label', fontsize=10)
#     plt.ylabel('Predicted Value', fontsize=10)
#     plt.title('True vs Predicted Values', fontsize=12)
#     plt.legend()
#     plt.grid(alpha=0.3)

#     # 2. 误差分布直方图
#     plt.subplot(1, 2, 2)
#     plt.hist(all_error, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
#     plt.xlabel('Absolute Error', fontsize=10)
#     plt.ylabel('Number of Samples', fontsize=10)
#     plt.title('Error Distribution (Avg MAE: {:.2f})'.format(np.mean(all_error)), fontsize=12)
#     plt.grid(alpha=0.3)

#     plt.tight_layout()
#     plt.savefig('test_visualization.png', dpi=300, bbox_inches='tight')
#     plt.show()
#     print('可视化结果已保存至：test_visualization.png')

# # -------------------- 主函数（支持批量测试和单张测试） --------------------
# if __name__ == '__main__':
#     # 配置参数（根据实际情况修改）
#     MODEL_PATH = '/home/ss/Videos/NeRV-master/decode_datapageNet/number_top5_weighted_best.pth'  # 训练好的模型路径
#     TEST_DATA_DIR = '/home/ss/Videos/NeRV-master/decode_datapageNet/dataset_复用/test_dataset5.0'  # 测试集目录（单文件夹）
#     SINGLE_IMAGE_PATH = '/home/ss/Videos/NeRV-master/decode_datapageNet/dataset_复用/test_dataset5.0/000001_135.bmp'  # 单张测试图片路径
#     ACC_THRESHOLD = 1.0  # 准确率误差阈值
#     BATCH_SIZE = 1

#     # 选择测试模式（二选一或都执行）
#     mode = 'batch'  # 'batch'（批量测试）或 'single'（单张测试）

#     if mode == 'batch':
#         # 批量测试
#         batch_test(
#             model_path=MODEL_PATH,
#             test_data_dir=TEST_DATA_DIR,
#             acc_threshold=ACC_THRESHOLD,
#             batch_size=BATCH_SIZE,
#             save_report=True
#         )
#     elif mode == 'single':
#         # 单张图片测试
#         single_image_test(
#             model_path=MODEL_PATH,
#             image_path=SINGLE_IMAGE_PATH,
#             acc_threshold=ACC_THRESHOLD
#         )




# #!/usr/bin/env python
# # -*- coding: utf-8 -*-
# import torch, torch.nn.functional as F
# from torchvision import transforms
# from PIL import Image, ImageFile
# import os, shutil, csv

# ImageFile.LOAD_TRUNCATED_IMAGES = True

# # ---------- 1. 模型定义（与训练完全一致） ----------
# class PositionalEncoding(torch.nn.Module):
#     def __init__(self, d_model, max_len=128):
#         super().__init__()
#         pe = torch.zeros(max_len, d_model)
#         pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
#         div = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
#         pe[:, 0::2] = torch.sin(pos * div)
#         pe[:, 1::2] = torch.cos(pos * div)
#         self.register_buffer('pe', pe)

#     def forward(self, x):
#         return x + self.pe[:x.size(1)]


# class TransformerCls(torch.nn.Module):
#     def __init__(self, num_classes=256, d_model=128, nhead=8, num_layers=4, dropout=0.1):
#         super().__init__()
#         self.patch_size = 4
#         self.n_patches = (32 // self.patch_size) ** 2
#         self.patch_proj = torch.nn.Conv2d(1, d_model, kernel_size=self.patch_size, stride=self.patch_size)
#         self.pos_enc = PositionalEncoding(d_model, max_len=self.n_patches + 1)
#         encoder_layer = torch.nn.TransformerEncoderLayer(
#             d_model=d_model, nhead=nhead, dropout=dropout,
#             activation='gelu', batch_first=True
#         )
#         self.transformer = torch.nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#         self.cls_token = torch.nn.Parameter(torch.randn(1, 1, d_model))
#         self.fc = torch.nn.Sequential(
#             torch.nn.LayerNorm(d_model),
#             torch.nn.Linear(d_model, num_classes)
#         )

#     def forward(self, x):
#         B = x.size(0)
#         patches = self.patch_proj(x)
#         patches = patches.flatten(2).transpose(1, 2)
#         cls_tokens = self.cls_token.expand(B, -1, -1)
#         seq = torch.cat([cls_tokens, patches], dim=1)
#         seq = self.pos_enc(seq)
#         out = self.transformer(seq)
#         return self.fc(out[:, 0])


# # ---------- 2. 加载权重 ----------
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# weight_path = '/home/ss/Videos/NeRV-master/decode_datapageNet/number_transformer_best.pth'
# model = TransformerCls().to(device)
# model.load_state_dict(torch.load(weight_path, map_location=device))
# model.eval()
# print('✅ Transformer 模型加载完成：', weight_path)

# # ---------- 3. 预处理 ----------
# transform = transforms.Compose([
#     transforms.Grayscale(num_output_channels=1),
#     transforms.ToTensor(),
#     transforms.Normalize([0.5], [0.5])
# ])


# # ---------- 4. 单张推理 ----------
# @torch.no_grad()
# def infer_image(path):
#     img = Image.open(path).convert('L')
#     tensor = transform(img).unsqueeze(0).to(device)
#     logit = model(tensor)
#     prob = F.softmax(logit, dim=1)
#     val, idx = torch.topk(prob, k=1, dim=1)
#     cont = idx.item()
#     return cont, round(cont)


# # ---------- 5. 批量测试 ----------
# def test_folder(folder, output_csv=None): #, error_folder=None
#     ext_set = {'.png', '.jpg', '.jpeg', '.bmp'}
#     total = 0
#     correct = 0
#     results = []

#     for root, _, files in os.walk(folder):
#         for file in files:
#             ext = os.path.splitext(file)[1].lower()
#             if ext not in ext_set:
#                 continue
#             total += 1
#             path = os.path.join(root, file)
#             name_no_ext = os.path.splitext(file)[0]
#             parts = name_no_ext.split('_')
#             if len(parts) != 2 or not parts[1].isdigit():
#                 print(f'警告：{file} 格式不符，跳过')
#                 continue
#             true_label = int(parts[1])

#             try:
#                 pred_cont, pred_round = infer_image(path)
#                 is_ok = (pred_round == true_label)
#                 correct += is_ok
#                 results.append((file, true_label, pred_cont, pred_round, is_ok))

#                 # if not is_ok and error_folder:
#                 #     os.makedirs(error_folder, exist_ok=True)
#                 #     dst_name = f'{name_no_ext}_true{true_label}_pred{pred_round}{ext}'
#                 #     shutil.copy2(path, os.path.join(error_folder, dst_name))

#                 print(f'{file}  GT:{true_label}  Pred:{pred_round}  {"✓" if is_ok else "✗"}')

#             except Exception as e:
#                 print(f'处理 {file} 失败：{e}')

#     if total == 0:
#         return
#     acc = correct / total * 100
#     print(f'\n总计：{total} 张  准确率：{acc:.2f}%')

#     if output_csv:
#         with open(output_csv, 'w', newline='', encoding='utf-8') as f:
#             writer = csv.writer(f)
#             writer.writerow(['文件名', '真实', '预测连续', '预测离散', '正确'])
#             writer.writerows(results)
#         print(f'结果已保存：{output_csv}')


# # ---------- 6. 运行 ----------
# if __name__ == '__main__':
#     test_dir = '/home/ss/Videos/NeRV-master/decode_datapageNet/dataset_复用/test_dataset5.0'
#     csv_file = '/home/ss/Videos/NeRV-master/decode_datapageNet/test_transformer.csv'
#     # err_dir = '/home/ss/Videos/NeRV-master/decode_datapageNet/test_error_transformer'
#     test_folder(test_dir, output_csv=csv_file) #, error_folder=err_dir