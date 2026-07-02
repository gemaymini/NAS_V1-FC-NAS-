from utils.compute_zen_score import compute_nas_score
from utils.compute_syncflow_score import do_compute_nas_score
from pydantic import BaseModel
from typing import Optional,List
import torch
import numpy as np
import math
import random
import copy
import time
from DataLoader import get_data
from utils.tools import calculate_differ
from utils.compute_zen_score import compute_nas_score
from utils.compute_syncflow_score import do_compute_nas_score
from utils.ntk import get_ntk_n
from utils.global_utils import myOption
from utils.graph_utils import is_full_dag,hash_module
from utils.compute_te_nas_score import compute_NTK_score
from Model.Construct_nasbench_style import CModel
import DataLoader


def get_one_code(opt:myOption):
    while(1):
        length = opt.cell_size
        matrix = np.zeros((opt.cell_size,opt.cell_size))
        bits = np.random.randint(0,2,int(length*(length-1)/2))
        k = 0
        for i in range(0,length):
            for j in range(i+1,length):
                matrix[i][j] = bits[k]
                k+=1
        # 除开第0列 不能有其他列全0
        matrix[0,1] = 1
        if(is_full_dag(matrix) and np.sum(matrix)<=int(opt.cell_size*1.5)):
            break

    return [matrix for i in range(opt.max_length)]


class idiv():
    def __init__(self,martixs,rates,opt):
        self.martixs = matrixs
        self.rates = rates
        self.opt = opt
        self.fitness = np.inf
        self.model = CModel(self.matrixs,self.rates,self.opt)
        self.get_fitness()

    def get_fitness(self):
        b = get_ntk_n(xloader=score_loader, networks=[self.model for i in range(5)],train_mode=True,num_batch=1)
        self.fitness = np.mean(b)

    def update(self):
        self.model = CModel(self.matrixs,self.rates,self.opt)
        self.get_fitness()


    def mutation(self):
        pass

    def crossover(self,B):
        pass



def Evolve():
    
    for gen in range(opt.max_gen):
        pass





if __name__ == '__main__':
    opt = myOption(data_dir="data",dataset='CIFAR100',num_workers=4,
                epochs=300,
                num_classes =100,
                optimizer = 'sgd',
                batch_size = 16,
                augmentation = True,
                learning_rate=0.1,
                momentum = 0.9,
                weight_decay = 1e-4,
                save_dir="./records",
                pop_size = 10,
                max_gen =5,
                cell_size = 5,
                max_length = 3,
                out_channels = [32,64,128],
                caiculate_time = 0

                )
    matrixs = get_one_code(opt)

    seed_value = 42   # 设定随机数种子

    np.random.seed(seed_value)
    random.seed(seed_value)
    import os
    os.environ['PYTHONHASHSEED'] = str(seed_value)  # 为了禁止hash随机化，使得实验可复现。

    torch.manual_seed(seed_value)     # 为CPU设置随机种子
    torch.cuda.manual_seed(seed_value)      # 为当前GPU设置随机种子（只用一块GPU）
    torch.cuda.manual_seed_all(seed_value)   # 为所有GPU设置随机种子（多块GPU）

    # torch.backends.cudnn.deterministic = True


    torch.manual_seed(42)
    score_loader = DataLoader.get_data(opt)['train_loader']
   
    best = np.inf
    tic = time.time()
    for i in range(5):
        matrixs =  get_one_code(opt)
        model = CModel(matrixs, rates=[[0.15,0.75,0.1],[0.1,0.8,0.1],[0.1,0.8,0.1]], opt=opt,down_sample=2).to("cuda")
        models = [model for i in range(5)]
        b = get_ntk_n(xloader=score_loader, networks=models,train_mode=True,num_batch=1)
        if(np.mean(b)<best):
            Model = model
            best = np.mean(b)
        print(np.mean(b),'\t',best)

    toc = time.time()
    print((toc-tic)/(24*60*60))
    del score_loader
    opt.batch_size = 256
    print(Model.get_parameter()/(1000**2),Model.get_flops()/(1000**3))
    from train_process import mymain
    mymain(opt, Model,describe="CELL:{}-LENGTH:{}-CHANNEL:{}-NTK:{:.2f}".format(opt.cell_size,opt.max_length,opt.out_channels,best))
