import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

# 准备数据，假设有一个矩阵X，每行代表一个样本
tsne = TSNE(n_components=2, learning_rate=200, perplexity=5, random_state=42)

def plot_embedding_2d(data):
    # 创建t-SNE对象，并设置参数
    F = []
    for index,one in enumerate(data):
        M = np.asarray(one.matrix)
        R = np.asarray(one.rate)
        C = np.asarray(one.out_channel)
        print(M.shape,R.shape,C.shape)
        X = []
        
        for m,r,c in zip (M,R,C):
            t= []
            # print(c.shape)
            t.extend(m.reshape(1,-1).tolist()[0])
            t.extend(r.reshape(1,-1).tolist()[0])
            t.extend(c.tolist())
            X.append(t)
        # X = [ np.vstack([m.reshape(1,-1),r,c]) for m,r,c in zip (M,R,C)]
        # print(X)
        F.extend(X)
        print(np.asarray(F).shape)
    X_tsne = tsne.fit_transform(np.asarray(F))

    for index,one in enumerate(data):
        # 应用t-SNE算法进行降维
        k = len(one.matrix)
        # X_tsne = tsne.fit_transform(X)
        plt.figure(figsize=(5, 5))
        
        plt.clf()
        plt.xlim(-200,200)
        plt.ylim(-200,200)
        plt.scatter(X_tsne[index*k:(index+1)*k, 0], X_tsne[index*k:(index+1)*k, 1])
        plt.savefig("/home/coder/project/NAS-DEMO/records/image\{}.png".format(index+1),dpi=500)
    