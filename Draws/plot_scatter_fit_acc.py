import matplotlib.pyplot as plt
import numpy as np
def plot_scatter_fit_acc():
    data = np.load("/home/coder/project/NAS-DEMO/records/acc_fit_param.npy",allow_pickle=True).item()
    print(data)
    plt.scatter(data['fits'],data["acc"])
    plt.savefig("/home/coder/project/NAS-DEMO/records/images/fit_acc.jpg",dpi=500)
    plt.cla()
    plt.scatter(data['params'],data["acc"])
    plt.savefig("/home/coder/project/NAS-DEMO/records/images/param_acc.jpg",dpi=500)

if __name__ == '__main__':
    plot_scatter_fit_acc()