import sys
sys.path.append('/home/meihongtao/data/NAS-DEMO')
from utils.global_utils import myOption
from utils.seed_config import setup_seed
from utils.global_utils import P
from Model.Construct_nasbench_style import CModel
from utils.compute_te_nas_score import compute_NTK_score
from utils.compute_syncflow_score import do_compute_nas_score
from utils.compute_NASWOT_score import compute_nas_score
import numpy as np

pop = np.load("/home/meihongtao/data/NAS-DEMO/records/populations/3x5-pops:50-gen:40-zen-seed:36-is_diffuse-True.npy",allow_pickle=True)[0]

ms,rs,cs = np.asarray(pop.matrix),np.asarray(pop.rate),np.asarray(pop.out_channel)
fitness =np.asarray(pop.fitness)
index2 = np.argsort(pop.fitness)[::-1]
ms,rs,cs = ms[index2],rs[index2],cs[index2]
fitness = fitness[index2]

DATA_SET = "CIFAR10"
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


for m,r,c,fit in zip(ms,rs,cs,fitness):
    model = CModel(matrixs=m,rates=r,out_channels=c,opt=opt,down_sample=2).to("cuda")
    model.train()
    score = 0
    for i in range(10):
        score += compute_nas_score(gpu='cuda:0', model=model,
                             resolution=32, batch_size=64)
    print(score)