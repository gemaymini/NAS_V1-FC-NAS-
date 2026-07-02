from pydantic import BaseModel
from typing import Optional,List
import distutils
import logging
import numpy as np
import os

# 控制器 控制模型训练演化的各种参数
class myOption(BaseModel):
    # 基本
    rank: int = 0
    num_classes: int = 10
    magic_number:int = 42
    # 平台 cpu,single
    device: str = 'cuda'
    # 默认是训练模型
    evaluate_only: bool = False
    # 训练设置
    start_epoch: int = 1
    epochs: int = 200
    save_dir: Optional[str] = None
    save_freq: int = 10
    input_image_size: int = 32
    print_freq: int = 60


    # 数据导入
    data_dir: str
    dataset: str
    num_workers: int = 1
    batch_size: int = 128

    # 优化器设置
    optimizer: str = 'sgd'
    momentum: float = 0.9
    adadelta_rho: float = 0.9
    adadelta_eps: float = 1e-9
    weight_decay: float = 4e-5
    
    # 学习率调整
    learning_rate: float 
    target_lr: Optional[float] = None
    lr_per_256: float = 0.1
    warmup: float = 0.0
    epoch_offset: float = 0.0
    lr_mode: str = "linear"
    lr_stage_list: Optional[List] = None
    lr_stage_decay: Optional[float] = None

    # Training tricks
    label_smoothing: bool = False
    weight_init: Optional[str] = 'xavier'
    nesterov: bool = True
    grad_clip: Optional[float] = False
    mixup: bool = False
    random_erase:bool = False

    # 数据增强 data augmentation
    augmentation:bool = False
    cutout:bool = False

    # BN layer
    bn_momentum: Optional[float] = None
    bn_eps: Optional[float] = None

    # 演化策略部分
    max_gen:int = 10
    pop_size:int = 10
    mutation_rate:float = 0.3
    crossover_rate:float = 0.3
    is_diffuse:bool = False
    proxy:str = "zen"

    # 个体设置
    max_length:int = 3
    cell_size:int = 5
    channels_seeds:List = [64,80,96,112,128]

    caiculate_time:float = 0
    

class P():
    def __init__(self,matrix,rate,out_channel,fitness) -> None:
        self.matrix = matrix
        self.rate = rate
        self.out_channel = out_channel
        self.fitness = fitness



def mkdir(dirname):
    if(os.path.exists(dirname)):
        pass
    else:
        os.makedirs(dirname)

def create_logging(log_filename=None, level=logging.INFO):
    if log_filename is not None:
        # with open(log_filename,"w") as f:
        #     f.close()
        # pass
        logging.basicConfig(
            level=level,
           
        )
    else:
        logging.basicConfig(
            level=level,
           
        )

