import numpy as np
import torch
import random
from torch import nn
from torchsummary import summary
from thop import profile
from Model.Evaluation import GetScore
from Blocks.blocks import *
import hashlib
# from VisualMartix import drawMartix
from torchstat import stat
import torchvision.models as models

# from ..utils.ntk import *
# from compute_zen_score import compute_nas_score

# build model by sub_branch
class Model(nn.Module):
    def __init__(self,Blocks) -> None:
        super().__init__()
        self.length = len(Blocks)
        self.Blocks = Blocks
        self.layer = nn.Sequential(*self.Blocks)


    def forward(self,x):

        x = self.layer(x)
        return x

# build model by main_branch and sub_branchs
class SuperModel(nn.Module):
    '''
    
    '''
    def __init__(self,Blocks,record) -> None:
        super().__init__()
        self.Blocks = nn.ModuleList()
        self.Records = nn.ModuleDict()
        self.InPut = InputBlock(3,32)
        self.OutPut = OutputBlock(32,10)
        for i in Blocks:
            self.Blocks.append(i)
        for x in range(len(self.Blocks)):
            for y in range(x+2,len(self.Blocks)):
                if(record[x][y]!=None):
                    self.Records["{}{}".format(x,y)] = record[x][y]
        # print(record)
        self.Outs = {}

    def forward(self,x):
        # 根据记录的分支信息来规定网络传播方向
        x = self.InPut(x)
        for index,block in enumerate(self.Blocks):
            self.Outs[index] = x
            in_channel = block.__dict__['in_channel']
            out_channel = in_channel
            for i in range(index+1):
                t = "{}{}".format(i,index)
                if( t in self.Records.keys()):
                    x_ = self.Records[t](self.Outs[index])
                    # out_channel += self.Records[t].__dict__['out_channel']
                    x = torch.cat((x,x_),dim=1)
            
            x = block(x)
        x = self.OutPut(x)
        return x

# 作废但保存
def GenerateSeq(max_length=20):
    seqs = []
    scores = []
    seeds = ["RB","DB","CB"]
    for i in range(1,21):
        scores = []
        for seed in seeds:
            seqs.append(seed)
            Blocks = ConstructNet(seqs)
            model = Model(Blocks)
            score = GetScore(model,epochs=5+i)
            scores.append(dict(score,seed))
            seqs.remove(seqs[-1])


def ConstructModelbySeq(seqs,k_seqs,in_channel,out_channel):
    '''
    根据序列编码来返回一个模型

    Args
    - seqs: 传入需要构造模型的序列编码
    - in_channel:该模型的输入通道
    - out_channel:该模型的输出通道

    return
    - 返回类型为nn.Module

    '''
    blocks = []
    for i,k in zip(seqs,k_seqs):
        # in order to keep dimension is equal , current in_channel is equal to previous block's out_channel
        Block = ConvBlock(in_channel,in_channel,kernel_size=k)
        if i == 1:
            Block = DensenetBlock(in_channel,in_channel,kernel_size=k)
        if i == 2:
            Block = ResidualBlock(in_channel,in_channel,kernel_size=k)
        if i == 3:
            Block = ConvBlock(in_channel,in_channel,kernel_size=k)
        blocks.append(Block)    
    # add last block to fit output
    blocks.append(TransitionBlock(in_channel,out_channel))
    model = Model(Blocks=blocks)
    return model

# build Net by martix
def ConstructNet(martix):
    '''
    根据一个特定规则编码三维矩阵自动生成一个模型
    
    return
    - 返回的也是受三维编码控制的模型
    '''
    length = martix.shape[0]

    # 获取主分支的编码 矩阵z0维的对角元素
    seqs = np.diagonal(martix[:,:,0])
    Blocks = []
    # add InputBlock at begin
    # Blocks.append(InputBlock(3))

     

    # 记录分支信息
    Records = np.empty((length,length),dtype=np.dtype(nn.Module))
    # 记录每个分支的输入输出通道信息
    Channel_Records = np.zeros((length,length,2),dtype=int)

    in_channel = 32
    for x,i in enumerate(seqs):
        for y in range(x+1,length):
            # 如果分支存在 则根据分支编码构建分支模型
            if(martix[x][y][0]>0):
                Records[x][y] = ConstructModelbySeq(martix[x][y][1:martix[x][y][0]],martix[y][x][1:martix[x][y][0]],in_channel,in_channel)
                Channel_Records[x][y][0] = in_channel
                Channel_Records[x][y][1] = in_channel
                # print(Channel_Records[x][y][1],'-----',x,'-',y)
        t_channel = in_channel

        # 如果这个主分支的某个单元接受了其他分支的输出，则需要对该单元的输入通道进行调整  
        for y in range(0,x+1):
            if(martix[y][x][0]>0 and Records[y][x]!=None): 
                t_channel = Channel_Records[y][x][1] + t_channel
                # print(t_channel,'+++',y,"-",x)
        Block = ConvBlock(t_channel,in_channel)    
        if i == 1:
            Block = DensenetBlock(t_channel,in_channel)
        if i == 2:
            Block = ResidualBlock(t_channel,in_channel)
        if i == 3:
            Block = ConvBlock(t_channel,in_channel)
        
        Blocks.append(Block)   
        

    ret = SuperModel(Blocks,Records)
    return ret

def get_one_model():
    max_len = 7
    main_seq = np.random.randint(1,4,max_len)
    print(main_seq)
    martix = np.zeros([max_len,max_len,max_len],dtype=int)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    kernel_list = [3,5,7]
 
    for x in range(0,max_len):
        if(x+1 < max_len ):
            y = x+1
            martix[x][y][0] = -1
        martix[x][x][0] = main_seq[x]
    for x in range(0,max_len-1):
        for y in range(x+2,max_len):
            rate = np.random.random(1)
            # print(rate)
            if(rate<0.85):
                martix[x][y][0] = np.random.randint(1,7)
            z = martix[x][y][0]
            if(z>0):
                z_seq = np.random.randint(1,4,z)
                k_seq = random.choices(kernel_list,k=z)
                martix[x][y][1:z+1] = z_seq
                martix[y][x][1:z+1] = k_seq
    # print(martix[:,:,0])

    # np.save('../log_info/a',martix)
    # drawMartix(martix)
    model = ConstructNet(martix)
    return model

if __name__ == '__main__':
    max_len = 7
    main_seq = np.random.randint(1,4,max_len)
    print(main_seq)
    martix = np.zeros([max_len,max_len,max_len],dtype=int)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    kernel_list = [3,5,7]
 
    for x in range(0,max_len):
        if(x+1 < max_len ):
            y = x+1
            martix[x][y][0] = -1
        martix[x][x][0] = main_seq[x]
    for x in range(0,max_len-1):
        for y in range(x+2,max_len):
            rate = np.random.random(1)
            # print(rate)
            if(rate<0.85):
                martix[x][y][0] = np.random.randint(1,7)
            z = martix[x][y][0]
            if(z>0):
                z_seq = np.random.randint(1,4,z)
                k_seq = random.choices(kernel_list,k=z)
                martix[x][y][1:z+1] = z_seq
                martix[y][x][1:z+1] = k_seq
    print(martix[:,:,0])

    # np.save('../log_info/a',martix)
    # drawMartix(martix)
    model = ConstructNet(martix)
    model.to(device)
    # from train_process import main
    # print(seqs,reds)
    


    

    # seqs = ['DE',"RB","CB","RB"]
    # blocks = ConstructNet(seqs)
    # model = Model(blocks).to('cpu')
    # summary(model.to(device),input_size=(3,32,32),device='cuda')
    input = torch.randn(1, 3, 32, 32).to(device)
    flops, params = profile(model,inputs=(input,))
    # stat(model, (3, 32, 32).to(device))
    print('FLOPs = ' + str(flops/1000**3) + 'G')
    print('Params = ' + str(params/1000**2) + 'M')
    opt = myOption(data_dir="data",dataset='CIFAR10',
                epochs=100,
                optimizer = 'adam',
                batch_size = 512,
                learning_rate=1e-3,target_lr=1e-5,save_dir="./records",
                weight_init='MSRAPrelu')
    
    main(opt, model)
    # a = compute_nas_score(0,model,1e-2,32,1,32)
    # print(a)
    # print(GetScore(model,epochs=200))


    
    
