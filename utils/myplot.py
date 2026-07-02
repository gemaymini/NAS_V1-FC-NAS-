import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from scipy.interpolate import interp1d
from matplotlib import cm
import numpy as np

class P():
    def __init__(self,matrix,rate,out_channel,fitness) -> None:
        self.matrix = matrix
        self.rate = rate
        self.out_channel = out_channel
        self.fitness = fitness

def scatter(info):
    plt.figure(figsize=(17,8))
    plt.subplot(1,2,1)
    plt.scatter([i[2] for i in info[32]], [i[3] for i in info[32]],color='r',label='c-32')
    plt.scatter([i[2] for i in info[64]], [i[3] for i in info[64]],color='g',label='c-64')
    plt.scatter([i[2] for i in info[128]], [i[3] for i in info[128]],color='b',label='c-128')
    plt.legend()
    plt.xlabel("NTK score")
    plt.ylabel("Zen score")
   
    plt.subplot(1,2,2)
    plt.scatter([i[0] for i in info[32]], [i[1] for i in info[32]],color='r',label='c-32')
    plt.scatter([i[0] for i in info[64]], [i[1] for i in info[64]],color='g',label='c-64')
    plt.scatter([i[0] for i in info[128]], [i[1] for i in info[128]],color='b',label='c-128')
    plt.legend()
    plt.xlabel("Parameters(M)")
    plt.ylabel("Flops(G)")
    
    plt.savefig("/home/coder/project/NAS-DEMO/records/images/5-cells(5).png",dpi=500)
    
    plt.close()

def box_plot():
    pops = np.load("/home/meihongtao/data/NAS-DEMO/records/populations/3x5-pops:50-gen:40-zen-seed:36-is_diffuse-True.npy",allow_pickle=True)
    print(pops)
    print(len(pops))
    print(pops[0])
    plt.rcParams['font.family'] = 'Times New Roman'
    # plt.rcParams['axes.unicode_minus'] = False
    print(pops[0].fitness)
    data = [i.fitness for i in pops]

    plt.figure(figsize=(7,3))
    plt.boxplot(data,labels=[i for i in range(len(pops))],showfliers=False)
    # plt.xlim(fontsize=4)
    plt.ylabel("Fitness")
    plt.xlabel("Generation")
    

    plt.savefig("./records/images/Evovle/boxplot_diffuse.png",dpi=500)

def gif():
    import numpy as np
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    from matplotlib.animation import FuncAnimation
    data = np.load("/home/meihongtao/data/NAS-DEMO/records/populations/4x5-pops:200-gen:40-zen-seed:36.npy",allow_pickle=True)
    # Create a 3D figure
    fig = plt.figure(figsize=(20,5))
    axs = []
    for i in range(4):
        ax = fig.add_subplot(1,4,i+1, projection='3d')
        ax.set_title("Cell-{}".format(i+1))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, 1)
        ax.set_xlabel('1x1')
        ax.set_ylabel('3x3')
        ax.set_zlabel('5x5')
        ax.invert_yaxis()
        ax.invert_xaxis()
        ax.view_init(30, 45)
        axs.append(ax)
    text = axs[0].text(0.5, 0.9, s='', transform=axs[0].transAxes, ha='center',z=1)
    plt.subplots_adjust(wspace=0.2)
    # Initialize an empty 3D scatter plot
    scs = []
    for i in range(4):
        sc = axs[i].scatter([], [], [], s=50,marker='o')
        scs.append(sc)

    # Set the 3D plot limits
    

    # Initialize function for the animation
    def init():
        for sc in scs:
            sc._offsets3d = (np.array([]), np.array([]), np.array([]))
        text.set_text('')
        return scs[0],text

    # Animation function, update the 3D scatter plot
    def animate(i):
        print(i)
       
        rates = data[i].rate
        fitness = np.asarray(data[i].fitness)
        index = np.argsort(fitness)
        index = index[::-1]
        # print(fitness[index[:20]])
        rates = np.asarray(rates)[index]
        for index,sc in enumerate(scs):
        # print(rates.shape)
            x = rates[:10,index,:,0].flatten()
            y = rates[:10,index,:,1].flatten()
            z = rates[:10,index,:,2].flatten()
        # print(x,y,z)
            sc._offsets3d = (x, y, z)
        text.set_text(f'Gen: {i+1}')
        return scs[0],text

    # Create the animation object
    ani = FuncAnimation(fig, animate, init_func=init, frames=40, interval=500, blit=True,repeat=False)

    # Save as GIF
    ani.save('3d_scatter_animation.gif', writer='pillow',dpi=300,)


def plot_diversity():
    data = np.load("/home/meihongtao/data/NAS-DEMO/records/populations/3x5-pops:50-gen:40-zen-seed:36-is_diffuse-True.npy",allow_pickle=True)
    data2 = np.load("/home/meihongtao/data/NAS-DEMO/records/populations/3x5-pops:50-gen:40-zen-seed:36-is_diffuse-False.npy",allow_pickle=True)
    import itertools
    temps = []
    diversities = []
    diversities2 = []
    # pre_size = len(self.fitness)
    # 将网络编码张开为一维向量
    for gen in range(len(data)):
        A,B = data[gen],data2[gen]
        temps = []
        temps2 = []
        for m,r,c in zip(A.matrix,A.rate,A.out_channel):
            m = np.asarray(m).flatten().tolist()
            r = np.asarray(r).flatten().tolist()
            c = np.asarray(c).flatten().tolist()
            t = []
            t.extend(m)
            t.extend(r)
            # t.extend(c)
            # print(t)
            temps.append(t)

        for m,r,c in zip(B.matrix,B.rate,B.out_channel):
            m = np.asarray(m).flatten().tolist()
            r = np.asarray(r).flatten().tolist()
            c = np.asarray(c).flatten().tolist()
            t = []
            t.extend(m)
            t.extend(r)
            # t.extend(c)
            # print(t)
            temps2.append(t)
        
        diversity = 0
        diversity2 = 0
        for i in range(len(temps)):
            u = np.asarray(temps[i])
            distance = 0
            for j in range(len(temps)):
                distance += np.linalg.norm(np.asarray(temps[j])-u)
            distance = distance/(len(temps))
            diversity += distance

        for i in range(len(temps2)):
            u = np.asarray(temps2[i])
            distance = 0
            for j in range(len(temps2)):
                distance += np.linalg.norm(np.asarray(temps2[j])-u)
            distance = distance/(len(temps2))
            diversity2 += distance
        # print(diversity,",",diversity2)
        diversities.append(diversity)
        diversities2.append(diversity2)
    for i in diversities:
        print(i)
    print("---")
    for i in diversities2:
        print(i)
    plt.plot([i+1 for i in range(len(diversities))], diversities)
    plt.plot([i+1 for i in range(len(diversities2))], diversities2)
    plt.ylim(0,max(diversities)*1.2)
    plt.savefig("/home/meihongtao/data/NAS-DEMO/records/images/Evovle/diversity.png",dpi=500)

def plot_fitness():
    data = np.load("/home/meihongtao/data/NAS-DEMO/records/populations/3x5-pops:50-gen:40-zen-seed:36-is_diffuse-True.npy",allow_pickle=True)
    data2 = np.load("/home/meihongtao/data/NAS-DEMO/records/populations/3x5-pops:50-gen:40-zen-seed:36-is_diffuse-False.npy",allow_pickle=True)
    import itertools
    temps = []
    FA = []
    FB = []
    # pre_size = len(self.fitness)
    # 将网络编码张开为一维向量
    for gen in range(len(data)):
        A,B = data[gen],data2[gen]
        
        FA.append(np.max(A.fitness))
        FB.append(np.max(B.fitness))

    for i in FA:
        print(i)
    print("---")
    for i in FB:
        print(i)
    # plt.plot([i+1 for i in range(len(diversities))], diversities)
    # plt.plot([i+1 for i in range(len(diversities2))], diversities2)
    # plt.ylim(0,max(diversities)*1.2)
    # plt.savefig("/home/meihongtao/data/NAS-DEMO/records/images/Evovle/diversity.png",dpi=500)


def plot_weights():
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']  # 将此替换为您喜欢的字体
    data = np.load("/home/meihongtao/data/NAS-DEMO/records/populations/3x5-pops:50-gen:40-zen-seed:36-is_diffuse-True.npy",allow_pickle=True)
    # pre_size = len(self.fitness)
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')


    # 创建坐标点
    x = np.linspace(0, 1, 1000)  # x取值范围
    y = np.linspace(0, 1, 1000)  # y取值范围

    # 创建网格
    X, Y = np.meshgrid(x, y)
    Z = 1 - X - Y  # 根据条件计算z
    
    w1 = []
    w2 = []
    w3 = []
    for gen in range(len(data)):
        index = np.argsort(data[gen].fitness)[::-1]
        A = np.asarray(data[gen].rate)[index]
        print(A.shape)
        A = A[:,1,:,:]
        A = A.reshape(-1,3)
       
        # print(type(A))
        avg = np.average(A, axis=0)
        # print(avg,(np.asarray(data[gen].fitness)[index])[:5])
        w1.append(avg[0])
        w2.append(avg[1])
        w3.append(avg[2])
    for i in range(len(w1)):
        print(w1[i])
    print("---")
    for i in range(len(w1)):
        print(w2[i])
    print("---")
    for i in range(len(w1)):
        print(w3[i])
    # ax.set_xlim(0, 1)
    # ax.set_ylim(0, 1)
    # ax.set_zlim(0, 1)
    colors = np.arange(1,len(w1)+1)
    # ax.plot(w1, w2, w3, label='3D Curve', color='blue', marker='o', linestyle='-')
    
    # ax.plot(w1, w2, w3, label='3D Curve', c=colors,)
    for i in range(len(w1) - 1):
        color = cm.viridis(colors[i+1])
        ax.plot([w1[i], w1[i + 1]], [w2[i], w2[i + 1]], [w3[i], w3[i+1]], c=color)
    # 绘制三维平面
    # ax.plot_surface(X, Y, Z, rstride=1, cstride=1, color='c', alpha=0.8)  
    # 将网络编码张开为一维向量
    # 使用scatter函数绘制坐标点并设置颜色
    ax.scatter(w1, w2, w3, c=colors, cmap='viridis', label='Colored Points')
    cbar = plt.colorbar(ax.scatter(w1, w2, w3, c=colors, cmap='viridis'),location="left")
    cbar.set_label('Generation')
   
    ax.set_xlabel('1x1')
    ax.set_ylabel('3x3')
    ax.set_zlabel('5x5')
    ax.set_xlim(min(w1), max(w1))
    ax.set_ylim(min(w2), max(w2))
    ax.set_zlim(min(w3), max(w3))
    ax.view_init(30, 45)
    # plt.plot([i+1 for i in range(len(diversities2))], diversities2)
    # plt.ylim(0,max(diversities)*1.2)
    plt.savefig("/home/meihongtao/data/NAS-DEMO/records/images/Evovle/weights_3d.png",dpi=500)

def plot_weights():
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']  # 将此替换为您喜欢的字体
    data = np.load("/home/meihongtao/data/NAS-DEMO/records/populations/3x5-pops:50-gen:40-zen-seed:36-is_diffuse-True.npy",allow_pickle=True)
    # pre_size = len(self.fitness)
    w1 = []
    w2 = []
    w3 = []
    for gen in range(len(data)):
        index = np.argsort(data[gen].fitness)[::-1]
        A = np.asarray(data[gen].rate)[index]
        print(A.shape)
        A = A[:10,2,:,:]
        A = A.reshape(-1,3)
       
        # print(type(A))
        avg = np.average(A, axis=0)
        # print(avg,(np.asarray(data[gen].fitness)[index])[:5])
        w1.append(avg[0])
        w2.append(avg[1])
        w3.append(avg[2])
    for i in range(len(w1)):
        print(w1[i])
    print("---")
    for i in range(len(w1)):
        print(w2[i])
    print("---")
    for i in range(len(w1)):
        print(w3[i])
    

def scatter_3d():
    import matplotlib.pyplot as plt
    import numpy as np


    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    n = 100
    data = np.load("/home/meihongtao/data/NAS-DEMO/records/populations/4x5-pops:200-gen:40-zen-seed:36.npy",allow_pickle=True)[-1]
    rates = data.rate
    fitness = np.asarray(data.fitness)
    index = np.argsort(fitness)
    index = index[::-1]
    print(fitness[index[:20]])
    rates = np.asarray(rates)[index]
    # rates = np.reshape(rates,(-1,3))
    # print(len(rates))
    # for rate in rates[:10]:
    #     print(rate.shape)
    #     print(rate)
    # print(len(rates[:,:,:,0]))
    print(rates.shape)
    # print(rates[:,0])
    for i in range(4):
        ax.cla()
        # print(rates[:,i,:,0], rates[:,i,:,1],rates[:,i,:,2])
        ax.scatter(rates[:10,i,:,0], rates[:10,i,:,1],rates[:10,i,:,2], marker='o')
    # ax.plot_surface(X=X,
    #             Y=Y,
    #             Z=1-X-Y,
    #             color='r',
    #             alpha=0.7
    #            )
    
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, 1)
        ax.set_xlabel('1x1')
        ax.set_ylabel('3x3')
        ax.set_zlabel('5x5')
        ax.invert_yaxis()
        ax.invert_xaxis()
        ax.view_init(30, 45)

        plt.savefig("/home/meihongtao/data/NAS-DEMO/records/images/scatter/test-{}.jpg".format(i),dpi=500)

if __name__ == '__main__':
    # box_plot()
    # scatter_3d()
    # gif()
    # plot_diversity()
    # plot_fitness()
    plot_weights()