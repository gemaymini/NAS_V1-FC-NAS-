import sys
sys.path.append('/home/meihongtao/data/NAS-DEMO')
from scale_func import myScaler

import copy,time
import numpy as np
from itertools import product

from train_process import m_train_process    
from utils.global_utils import myOption
from utils.seed_config import setup_seed
from utils.global_utils import P
from Model.Construct_nasbench_style import CModel

SCALE_DEEPS = [4,5]
SCALE_WIDTH = [2,2.5]
DATA_SET = "CIFAR10"
FILE_NAME = DATA_SET+"-"+"W-D"
opt = myOption(data_dir="data",dataset=DATA_SET,num_workers=10,
            epochs=600,
            num_classes =10,
            optimizer = 'sgd',
            batch_size = 256,
            augmentation = True,
            learning_rate=0.1,
            momentum = 0.9,
            weight_decay = 5e-4,
            save_dir="/home/meihongtao/data/NAS-DEMO/extra_exp/compare_cifar/records",
            pop_size = 50,
            max_gen =40,
            cell_size = 5,
            max_length = 4,
            caiculate_time = 0,
            mixup = True,
            label_smoothing = True,
            lr_stage_list = [60,120,160],
            warmup = 5,
            random_erase = True,
            cutout = False,
            lr_mode = "cosine",
            device = "cuda:0",
            magic_number = 38
            )


if __name__ == '__main__':
    pop = np.load("/home/meihongtao/data/NAS-DEMO/records/populations/3x5-pops:50-gen:40-zen-seed:36-is_diffuse-True.npy",allow_pickle=True)[-1]
    ms,rs,cs = np.asarray(pop.matrix),np.asarray(pop.rate),np.asarray(pop.out_channel)
    fitness =np.asarray(pop.fitness)
    print(fitness)
    index2 = np.argsort(pop.fitness)[::-1]
    print(index2)
    ms,rs,cs = ms[index2],rs[index2],cs[index2]
    fitness = fitness[index2]
    print(fitness)
    temps = []
    for m,r,c in zip(ms,rs,cs):
        m = np.asarray(m).flatten().tolist()
        r = np.asarray(r).flatten().tolist()
        c = np.asarray(c).flatten().tolist()
        t = []
        t.extend(m)
        t.extend(r)
        t.extend(c)
        # print(t)
        temps.append(t)
    temps = np.asarray(temps)
    print(temps.shape)
    # ret,index =np.unique(temps,axis=0,return_index=True)
    unique_vectors, indices = np.unique(copy.deepcopy(temps), axis=0,return_index=True)

    # 对索引进行排序以保持原始顺序
    sorted_indices = np.argsort(indices)
    sorted_unique_vectors = cs[sorted_indices]
    # print(sorted_unique_vectors[:])
   

    # 使用 itertools.product 获取两个集合的组合
    result = list(product(SCALE_DEEPS, SCALE_WIDTH))

    print(result)
    for s_d,s_w in result:
        print('-'*50)
        # index = 2 时网络性能最好
        index = sorted_indices[2]
        i = 2
        m,r,c = myScaler(s_d,s_w,ms[i],rs[i],cs[i])

        model = CModel(m,r,c,opt,down_sample=2)
        total = sum([param.nelement() for param in model.parameters()])
        print(model.get_parameters()/(1024**2),total/(1000**2))
        acc = m_train_process(opt,model,save_desc="{}-Param:{:.4f}M-Scale-D:{}-W:{}-Index:{}".format(DATA_SET,model.get_parameters()/(1024**2),s_d,s_w,index+1),saveModel=True,describe="5E-4-CIFAR100-W-D")
        mes_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
        with open("/home/meihongtao/data/NAS-DEMO/extra_exp/compare_cifar/{}.txt".format(FILE_NAME),"a+") as f:
            messgae = mes_time+"\t"+"Param:{:.4f}M\tBest Acc:{:.2f}\tScale-D:{}-W:{}\tIndex:{}".format(model.get_parameters()/(1024**2),acc,s_d,s_w,index+1)
            f.write(messgae+'\n')
    with open("/home/meihongtao/data/NAS-DEMO/extra_exp/compare_cifar/{}.txt".format(FILE_NAME),"a+") as f:
        f.write("-"*20+'\n')