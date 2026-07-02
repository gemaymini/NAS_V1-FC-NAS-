

import copy,time
import numpy as np

from train_process import m_train_process    
from utils.global_utils import myOption
from utils.seed_config import setup_seed
from utils.global_utils import P
from Model.Construct_nasbench_style import CModel
from scale_func import myScaler

# SEEDS = [42,36,88,66,22]
DATA_SET = "IMAGENET"
SCALE_DEEP = 4
SCALE_WIDTH = 2
FILE_NAME = DATA_SET+"-"+"DEEP-{}-WIDTH-{}".format(SCALE_DEEP,SCALE_WIDTH)

def scale_op(A,factor):
    w = np.linspace(1,factor,len(A))
    ret = []
    for w_,a in zip(w,A):
        a = int(a*w_)
        ret.append(a)
    return ret

opt = myOption(data_dir="data",dataset=DATA_SET,num_workers=16,
            epochs=120,
            num_classes =1000,
            optimizer = 'sgd',
            batch_size = 128,
            augmentation = True,
            learning_rate=0.1,
            momentum = 0.9,
            weight_decay = 1e-5,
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
            magic_number = 42,
            input_image_size= 224,
            print_freq = 100,
            )

if __name__ == "__main__":
    pop = np.load("./records/populations/3x5-pops:50-gen:40-zen-seed:36-is_diffuse-True.npy",allow_pickle=True)[-1]
    ms,rs,cs = np.asarray(pop.matrix),np.asarray(pop.rate),np.asarray(pop.out_channel)
    fitness =np.asarray(pop.fitness)
    index2 = np.argsort(pop.fitness)[::-1]
    ms,rs,cs = ms[index2],rs[index2],cs[index2]
    fitness = fitness[index2]
    # print(fitness)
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
    # print(index2)
    ret,index =np.unique(temps,return_index=True,axis=0)
    # print(fitness[index])

    index = sorted(index)
    # print(fitness[index])
    # model = resnet50(num_classes=100)
    # total = sum([param.nelement() for param in model.parameters()])
    # print(total/(1000**2))
    # mymain(opt,model)
    best_acc = []
    
    # 不同随机数种子
    
    m,r,c = np.asarray(m),np.asarray(r),np.asarray(c)
    old = copy.deepcopy(cs[2])
    i = 2
    count = i+1

    m,r,c = myScaler(SCALE_DEEP,SCALE_WIDTH,ms[i],rs[i],cs[i])
    model = CModel(matrixs=m,rates=r,out_channels=c,opt=opt,down_sample=2)
    model.train()
    total = sum([param.nelement() for param in model.parameters()])
    print(model.get_parameters()/(1024**2),total/(1000**2),old,c)
    acc = m_train_process(opt,model,save_desc="{}-Param:{:.4f}M-Scale-D:{}\tScale-W:{}\tIndex:{}-Seed:{}".format(DATA_SET,model.get_parameters()/(1024**2),SCALE_DEEP,SCALE_WIDTH,count,opt.magic_number),describe="iamgentlog")
    
    mes_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
    with open("./records/logs/{}.txt".format(FILE_NAME),"a+") as f:
        messgae = mes_time+"\t"+"Param:{:.4f}M\tBest Acc:{:.2f}\tScale-D:{}\tScale-W:{}\tIndex:{}-Seed:{}".format(model.get_parameters()/(1024**2),acc,SCALE_DEEP,SCALE_WIDTH,count,opt.magic_number)
        f.write(messgae+'\n')


