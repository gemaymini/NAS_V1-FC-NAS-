

import copy,time
import numpy as np

from train_process import m_train_process    
from utils.global_utils import myOption
from utils.seed_config import setup_seed
from utils.global_utils import P
from Model.Construct_nasbench_style import CModel


DATA_SET = "CIFAR10"
FILE_NAME = DATA_SET+"-"+"VALID-ZENSCORE"

opt = myOption(data_dir="data",dataset=DATA_SET,num_workers=4,
            epochs=600,
            num_classes =10,
            optimizer = 'sgd',
            batch_size = 256,
            augmentation = True,
            learning_rate=0.1,
            momentum = 0.9,
            weight_decay = 5e-4,
            save_dir="./records",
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

if __name__ == "__main__":
    pop = np.load("./records/populations/3x5-pops:50-gen:40-zen-seed:36-is_diffuse-True.npy",allow_pickle=True)[0]
    ms,rs,cs = np.asarray(pop.matrix),np.asarray(pop.rate),np.asarray(pop.out_channel)
    fitness =np.asarray(pop.fitness)
    index2 = np.argsort(pop.fitness)[::-1]
    ms,rs,cs = ms[index2],rs[index2],cs[index2]
    fitness = fitness[index2]
    print(min(fitness),max(fitness))
    temps = []
    for m,r,c,fit in zip(ms,rs,cs,fitness):
        model = CModel(matrixs=m,rates=r,out_channels=c,opt=opt,down_sample=2)
        model.train()
        total = sum([param.nelement() for param in model.parameters()])
        print(model.get_parameters()/(1000**2),total/(1000**2),c)
        acc = m_train_process(opt,model,save_desc="{}-Param:{:.4f}M".format(DATA_SET,model.get_parameters()/(1024**2)),saveModel=False,describe="valid_zen_score")
        
        mes_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
        with open("./records/logs/{}.txt".format(FILE_NAME),"a+") as f:
            messgae = mes_time+"\t"+"Param:{:.4f}M\tBest Acc:{:.2f}\tFitness:{}".format(model.get_parameters()/(1024**2),acc,fit)
            f.write(messgae+'\n')
        
