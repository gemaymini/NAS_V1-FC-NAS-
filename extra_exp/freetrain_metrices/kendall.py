import numpy as np
from scipy.stats import kendalltau
acc = []
zens = []
with open("/home/meihongtao/data/NAS-DEMO/extra_exp//freetrain_metrices/acc.txt",mode='r') as f:
    for l in f.readlines():
        acc.append(float(l.strip()))
with open("/home/meihongtao/data/NAS-DEMO/extra_exp//freetrain_metrices/zen_score.txt",mode='r') as f:
    for l in f.readlines():
        zens.append(float(l.strip()))
print(acc) 

# 生成两组示例数据
x = np.array([1, 2, 3, 4, 5])
y = np.array([5, 4, 3, 2, 1])

tau, p_value = kendalltau(acc, zens)

print(f"Kendall's tau: {tau}")
print(f"P-value: {p_value}")