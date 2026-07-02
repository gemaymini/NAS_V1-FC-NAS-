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

SCALE_DEEPS = [0,1,3]
SCALE_WIDTH = [1,1.5,2]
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
            save_dir="/home/meihongtao/data/NAS-DEMO/extra_exp/we_influence/records",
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
            magic_number = 2006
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
    
    i = 2
    m,r,c = ms[i],rs[i],cs[i]
    
    
    
    r_1x1 = np.zeros(shape=(3,5,3),dtype=float)
    r_1x1[:,:,0] = 1.0
    
    r_3x3 = np.zeros(shape=(3,5,3),dtype=float)
    r_3x3[:,:,1] = 1.0
    
    r_5x5 = np.zeros(shape=(3,5,3),dtype=float)
    r_5x5[:,:,2] = 1.0
    
    ds = ["1x1",'3x3','5x5','ori']
    r_s = [r_1x1,r_3x3,r_5x5,r]
    
    for rr,dd in zip(r_s,ds):
        model = CModel(m,rr,c,opt,down_sample=2)
        acc = m_train_process(opt,model,save_desc="{}-CIFAR10-5".format(dd),saveModel=True,describe="5E-4-CIFAR10-W-D-5")
        print(acc)
        
    