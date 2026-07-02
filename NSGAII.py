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
from utils.global_utils import myOption
from utils.graph_utils import is_full_dag,hash_module
from utils.ntk import *
from Model.Construct_nasbench_style import CModel

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OPS = ['+c3','&c3','+c5','&c5','+c1','&c1']



class Idivi():
    def __init__(self,matrixs:List,loader,opt:myOption):
        self.matrixs = matrixs
        self.opt = opt
        self.ntk = 0
        self.zen_score = 0
        self.index = 0
        self.rank = 1
        self.distance = 0
        self.loader = loader
        self.update()

    def update(self):
        t_model = CModel(
            matrixs=self.matrixs,
            opt=self.opt).to(opt.device)
        
        tic = time.time()
        self.ntk = get_ntk_n(networks=[t_model],xloader=self.loader,num_batch=5,train_mode=True)[0]

        # self.zen_score = compute_nas_score(gpu='0',model=t_model,resolution=self.opt.input_image_size,batch_size=16,repeat=32,mixup_gamma=1e-2)['avg_nas_score']
        self.syncflow_score = do_compute_nas_score(gpu='0', model=t_model, resolution=opt.input_image_size, batch_size=16)
        self.opt.caiculate_time += time.time() - tic
    
    def get_model(self): 
        return CModel(
            matrixs=self.matrixs,
            opt=self.opt).to(opt.device)





def Init_Populations(opt:myOption):
    length = opt.cell_size
    pop_size = opt.pop_size
    populations = []
    operates = []
    buckets = []
    while(len(populations)<100):
        matrix = np.zeros((length,length))
        bits = np.random.randint(0,2,int(length*(length-1)/2))
        k = 0
        for i in range(0,length):
            for j in range(i+1,length):
                matrix[i][j] = bits[k]
                k+=1
        # 除开第0列 不能有其他列全0
        matrix[0,1] = 1
        if(is_full_dag(matrix) and np.sum(matrix)<=11):
            op = np.random.choice(opt.OPS,size=length,replace=True)
            hash_code = hash_module(matrix, op)
            if(hash_code not in buckets):
                buckets.append(hash_code)
                populations.append(matrix)
                operates.append(op)
            else:
                continue
    differs = calculate_differ(populations)

    index = np.flip(np.argsort(differs)) 
    # print(index[:200])
    final_opers = [operates[i] for i in index[:20]]
    final_popus = [populations[i] for i in index[:20]]

    ori_batch_size = opt.batch_size
    opt.batch_size = 16
    loaders = get_data(opt)
    # 改回原来的batch size
    opt.batch_size = ori_batch_size
    pops = []
    for k in range(pop_size):
        # 随机产生三个结构矩阵
        matrixs = [final_popus[index] for index in np.random.choice(range(len(final_popus)),size=opt.max_length,replace=True)]    
        # 根据编码产生个体
        indiv = Idivi(matrixs=matrixs,opt=opt,loader=loaders['train_loader'])
        pops.append(indiv)

    
    # 返回种群
    return pops

def is_dominate(p1,p2):
    A = [p1.ntk,p1.syncflow_score]
    B = [p2.ntk,p2.syncflow_score]
    for a,b in zip(A,B):
        if(a>b):
            return False
    return True


def compare(p1:Idivi, p2:Idivi):
    # return 0同层 1 p1支配p2
    # 每个维度越小越优秀
    # 计D次
    A = [p1.ntk,-p1.syncflow_score]
    B = [p2.ntk,-p2.syncflow_score]
    p1_dominate_p2 = True  # p1 更小
    p2_dominate_p1 = True
    for a,b in zip(A,B):
        if a > b:
            p1_dominate_p2 = False
        if a < b:
            p2_dominate_p1 = False

    if p1_dominate_p2 == p2_dominate_p1:
        return 0
    return 1 if p1_dominate_p2 else -1

def my_compare(A,B):
    if(A.ntk < B.ntk or A.syncflow_score<float(B.syncflow_score)):
        if(A.ntk < B.ntk and A.syncflow_score<float(B.syncflow_score)):
            return True
        else:
            return False
    else:
        return False

def Mutation(idivi: Idivi):
    length = idivi.matrixs[0].shape[0]
    while(1):
        matrix = np.zeros((length,length))
        bits = np.random.randint(0,2,int(length*(length-1)/2))
        k = 0
        for i in range(0,length):
            for j in range(i+1,length):
                matrix[i][j] = bits[k]
                k+=1
        if(is_full_dag(matrix)):
            point = np.random.randint(0,len(idivi.matrixs))
            idivi.matrixs[point] = matrix
            idivi.update()
            break
    return idivi

def Crossover(A: Idivi,B: Idivi):
    index = np.random.randint(0,len(A.matrixs))
    t = A.matrixs[index]
    A.matrixs[index] = B.matrixs[index]
    B.matrixs[index] = t
    A.update()
    B.update()

    return A, B

def fast_non_dominated_sort2(R):
    # 非支配排序操作
    # 默认调用之前，改执行的动作已经执行过了
    R_len = len(R)
    n = np.zeros(shape=R_len)  # 被支配数
    S = []  # 支配了那些成员
    F = [[]]  # 每层个体编号（对R）
    for i in range(R_len):
        Sp = []
        n[i] = 0
        for j in range(R_len):
            if i == j:
                continue
            if is_dominate(R[i],R[j]):
                Sp.append(j)
            if is_dominate(R[j],R[i]):
                n[i] += 1
        S.append(Sp)
        if n[i] == 0:
            R[i].rank = 0
            F[0].append(i)

    i = 0
    while len(F[i]) != 0:
        Q = []  # i+1层
        for p in F[i]:
            for q in S[p]:
                n[q] -= 1
                if n[q] == 0:
                    R[q].rank = i + 1
                    Q.append(q)
        i += 1
        F.append(Q)
    F.pop()

    # 转化为实际的人
    F_obj = []
    for rank in F:
        rank_obj = [R[p_idx] for p_idx in rank]
        F_obj.append(rank_obj)

    return F_obj  # 每层包含的实际的人

def fast_non_dominated_sort(P):
    # 成员编号为 0 ~ P_size-1
    P_size = len(P)
    # 被支配数
    n = np.full(shape=P_size, fill_value=0)
    # 支配的成员
    S = []
    # 每层包含的成员编号们
    f = []  # 0 开始
    # 所处等级
    rank = np.full(shape=P_size, fill_value=-1)

    f_0 = []
    for p in range(P_size):
        n_p = 0
        S_p = []
        for q in range(P_size):
            if p == q:
                continue
            cmp = compare(P[p], P[q])
            if cmp == 1:
                S_p.append(q)
            elif cmp == -1:  # 被支配
                n_p += 1
        S.append(S_p)
        n[p] = n_p
        if n_p == 0:
            rank[p] = 0
            f_0.append(p)

    f.append(f_0)  # 这时候f[0]必存在

    i = 0
    while len(f[i]) != 0:  # 可能还有i+1层
        Q = []
        for p in f[i]:  # i层中每个个体
            for q in S[p]:  # 被p支配的个体
                n[q] -= 1
                if n[q] == 0:
                    rank[q] = i + 1
                    Q.append(q)
        i += 1
        f.append(Q)
    for _ in f:
        for index in _:
            i = P[index]
            print(i.rank,'\t',-i.syncflow_score,'\t',i.ntk)
    print(rank,f)
    return rank, f


def NSGA_2(opt:myOption):
    
    # 初始化种群，记录个体的多个指标
    P = Init_Populations(opt)
    for gen in range(opt.max_gen):
        for p in P:
            p.rank = -1
            p.distance = -1
        rank,F = fast_non_dominated_sort(P)
        
        print("GEN"+'-'*50)
        

    return P

if __name__ == '__main__':
    opt = myOption(data_dir="data",dataset='CIFAR100',num_workers=4,
                epochs=300,
                num_classes =100,
                optimizer = 'adam',
                batch_size = 256,
                augmentation = True,
                learning_rate=0.1,
                momentum = 0.9,
                weight_decay = 1e-4,
                save_dir="./records",
                pop_size = 10,
                max_gen =5,
                cell_size = 5,
                max_length = 4,
                out_channels = [64,64,128,128],
                caiculate_time = 0
                )
   
    tic = time.time()
    Population = NSGA_2(opt)
    toc = time.time()
    print((toc-tic)/(60*24*60),opt.caiculate_time/(60*24*60))
    
    from train_process import mymain
    # print(Population[0].get_model().get_parameter()/(1000**2),Population[0].get_model().get_flops()/(1000**3))
    mymain(opt,Population[0].get_model())
   