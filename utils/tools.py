import numpy as np
import matplotlib
import matplotlib as mpl
import matplotlib.pyplot as plt
import os

def draw_hist():
    scores = np.load("scores.npy")
    plt.hist(scores,np.arange(60,90,2))
    plt.savefig("hist.jpg",dpi=300)

def statistic():
    popus = np.load("populations.npy")
    scores = np.load("scores.npy")
    k = np.zeros((7,7))
    for i,contri in zip(popus,scores-np.mean(scores)):
        k = k + i
    
    print(k.shape)
    print(scores>np.mean(scores))
    k = np.around(k,decimals=2)
    print(k)
    return k

def draw_(m):
    x_axis = ["1", "2", "3", "4",
                "5", "6", "7"]
    y_axis = ["1", "2", "3", "4",
                "5", "6", "7"]

    fig, ax = plt.subplots()
    im = ax.imshow(m)

    # Show all ticks and label them with the respective list entries
    ax.set_xticks(np.arange(len(x_axis)), labels=x_axis)
    ax.set_yticks(np.arange(len(y_axis)), labels=y_axis)

    # Rotate the tick labels and set their alignment.
    # plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
    #         rotation_mode="anchor")

    # Loop over data dimensions and create text annotations.
    for i in range(len(x_axis)):
        for j in range(len(y_axis)):
            text = ax.text(j, i, m[i, j],
                        ha="center", va="center", color="w")

    ax.set_title("Connection Count")
    fig.tight_layout()
    plt.savefig("Connection Count.jpg",dpi=300)

def calculate_differ(populations):
    differs = []
    for i in range(len(populations)):
        k = 0
        for j in range(len(populations)):
            if(i!=j):
                k =k + np.sum(np.abs(populations[i]-populations[j])) 
        k = k/99
        differs.append(k)
    np.save("differs.npy", differs)
    return differs

def indivi_to_file(martix,score,num_gen):
    seqs = martix.flatten()
    seqs = list(seqs)
    seqs.append(score)
    f_name = os.path.join('log_info',"generation_{}.txt".format(num_gen))
    with open(f_name,'a') as f:
        f.writelines(str(seqs))
        f.write('\n')
        f.close()



if __name__ == '__main__':
    k = statistic()
    draw_hist()
    draw_(k)