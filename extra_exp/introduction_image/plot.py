import matplotlib.pyplot as plt
import numpy as np
plt.rcParams['font.family'] = 'Times New Roman'

# 数据
x_values = np.array([22400, 100, 10,0.5, 96, 0.05, 1.5, 1.65, 35, 23, 1.13,0.02,4,2000,0.01])
y_values = np.array([96.35, 93.08, 95.77,96.46, 95.62, 97.37, 97, 93.72, 96.78, 96.4, 96.93,96.95,97.25,96.59,96.96])
sizes = np.array([37.4, 11.2, 23.4,4.6, 6.1, 3.8, 3.3, 0.7, 2.9, 1.5, 1.16,2, 3.3,3.3,1.01])
labels = ['NSA-RL', 'MeTaQNN', 'ENAS(macro)','ENAS(micro)', 'Block-QNN-S', 'TE-NAS','DARTS','FPSO','CNN-GA','SaMuNet','EPCNAS-C','LoNAS','NSGA-Net','NASNet','ours']

colors = plt.cm.tab20(np.linspace(0, 1, len(x_values)))
# 创建一个图形和轴
fig, ax = plt.subplots()

# ax.figure(figsize=(10,7))

# 绘制气泡图，x 轴使用对数幅度
ax.scatter(x_values, y_values, s=sizes * 100, alpha=0.9,c=colors)

ax.set_xlim(0.005,100000)
ax.set_ylim(92.5,97.7)

handles = []
for i, method_name in enumerate(labels):
    handles.append(plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[i], markersize=10, label=method_name))


# 添加图例
ax.legend(handles=handles, loc='best')
# 设置 x 轴为对数刻度
ax.set_xscale('log')


# 设置轴标签
ax.set_xlabel('GPU days (Log Scale)',fontsize=12)
ax.set_ylabel('Accuracy',fontsize=12)
plt.tight_layout()
# ax.legend(loc='best')
# 显示图形
plt.savefig("./intro_compare.svg",dpi=500)