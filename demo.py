# ###################################  八邻域Top5纠错算法——权重定值（全图纠错）  ##################################
# import pickle
# import numpy as np
# from scipy.ndimage import generate_binary_structure, iterate_structure
# import matplotlib.pyplot as plt
# import scipy.io as sio

# # ---------- 1. 读数据 ----------
# pkl_path = '/home/tangcheng/liyuan/decode_datapageNet/dataset_复用/纠错网络输入特征矩阵/test_probabilities180_320_5_batch1.pkl'
# with open(pkl_path, 'rb') as f:
#     data = pickle.load(f)

# prob = data['probabilities']          # (57600, 256)
# true = data['true_labels']            # (57600,)
# error = data['error_seq']             # 原始错误位置索引
# pred = data['pred_labels']            # (57600,)

# pred = np.array(pred) 
# true = np.array(true)
# error_idx = np.array(error)           # 记录原始错误位置，用于评估

# H, W = 180, 320
# N = H * W
# true_map = true.reshape(H, W)
# pred_map = pred.reshape(H, W)

# w1 = 7/9   # 中心权重
# w2 = 1/9   # 邻居权重

# # ---------- 2. 预生成 8-邻域偏移 ----------
# offsets = np.array([[-1,-1], [-1,0], [-1,1],
#                     [ 0,-1],         [ 0,1],
#                     [ 1,-1], [ 1,0], [ 1,1]])

# def top5_mask(vec):
#     m = np.zeros(256, dtype=vec.dtype)
#     top5 = np.argpartition(vec, -5)[-5:]
#     m[top5] = vec[top5]
#     return m

# def inside(h, w, H, W):
#     return 0 <= h < H and 0 <= w < W

# # ---------- 3. 全图投票（所有57600个位置）----------
# print("开始对全图所有位置进行投票纠错...")
# final_lab = pred.copy()  # 关键修改1：用pred初始化，而非true

# # 关键修改2：遍历所有N个像素，而不仅是error_idx
# for idx in range(N):  # 0 到 57599
#     i, j = divmod(idx, W)
    
#     # 中心贡献
#     accum = top5_mask(prob[idx]) * w1
    
#     # 8邻居贡献
#     for di, dj in offsets:
#         ni, nj = i + di, j + dj
#         if inside(ni, nj, H, W):
#             n_idx = ni * W + nj
#             accum += top5_mask(prob[n_idx]) * w2
    
#     final_lab[idx] = np.argmax(accum)

# print("全图投票完成")

# # ---------- 4. reshape 并评估 ----------
# final_map = final_lab.reshape(H, W)

# # 关键修改3：多维度评估
# original_acc = np.mean(pred == true)                    # 原始准确率
# overall_acc = np.mean(final_lab == true)                # 纠错后整体准确率

# print(f'\n========== 整体评估 ==========')
# print(f'原始整体准确率      : {original_acc:.4f} ({np.sum(pred==true)}/{N})')
# print(f'纠错后整体准确率    : {overall_acc:.4f} ({np.sum(final_lab==true)}/{N})')
# print(f'准确率变化          : {(overall_acc-original_acc)*100:+.2f}%')

import matplotlib.pyplot as plt

# 数据
x = ['A', 'B', 'C', 'D']
y = [10, 15, 7, 12]

# 绘制柱状图
plt.bar(x, y, color='skyblue', edgecolor='blue')

# 添加标题和坐标轴标签
plt.title('示例柱状图')
plt.xlabel('类别')
plt.ylabel('值')

# 显示网格（可选）
plt.grid(axis='y', linestyle='--', alpha=0.7)

# 显示数值标签（可选）
for i, v in enumerate(y):
    plt.text(i, v + 0.5, str(v), ha='center')

plt.tight_layout()
plt.show()