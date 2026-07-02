import os,sys,math
sys.path.append('./')
import numpy as np
import copy
import torch
import torch.nn.functional as F
from torch import nn
from torchsummary import summary
from thop import profile

from Blocks import *

from utils.graph_utils import is_full_dag,hash_module

from utils.ntk import *

from torchvision import datasets, transforms
from utils.tools import calculate_differ
from utils.compute_zen_score import compute_nas_score
from utils.global_utils import myOption
# from train_process import mymain
from DataLoader import get_data
# from Evaluation import GetScore
from torchvision.models import resnet18


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks
class ECABlock(nn.Module):
    """Constructs a ECA module.

    Args:
        channel: Number of channels of the input feature map
        k_size: Adaptive selection of kernel size
    """
    def __init__(self, channel, k_size=3):
        super(ECABlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False) 
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # feature descriptor on the global spatial information
        y = self.avg_pool(x)

        # Two different branches of ECA module
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)

        # Multi-scale information fusion
        y = self.sigmoid(y)

        return x * y.expand_as(x)
    
class FlexibleConV(nn.Module):
    def __init__(self,in_channel, out_channel,kernel_sizes=[1,3,5],rates=[0.9,0.05,0.05],in_image_size=32,is_ECABlock = False):
        super().__init__()
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.kernel_sizes = kernel_sizes
        self.pairs = {'3':1,'5':2,'7':3,'1':0}
        self.rates = rates
        self.in_image_size = int(in_image_size)
        self.is_ECABlock = is_ECABlock
        self.batchNorm2d = nn.BatchNorm2d( out_channel )
      
        assert len(self.rates) == len(self.kernel_sizes)

        if self.is_ECABlock:
            self.ECABlock = ECABlock(channel=self.out_channel)
        
        self.out_channels = [int(self.out_channel*i) for i in self.rates]
        if(sum(self.out_channels)!=self.out_channel):
            self.out_channels[-1] = self.out_channel - sum(self.out_channels[:-1])
      
        self.convs = nn.ModuleList()
    
        for out_, kernel_size in zip(self.out_channels,self.kernel_sizes):
            if(out_ >0):
                if kernel_size>1:
                    self.convs.append(nn.Sequential(
                        nn.Conv2d(in_channels=self.in_channel,out_channels=self.in_channel,kernel_size=kernel_size, stride=1, padding=self.pairs[str(kernel_size)],groups=self.in_channel,bias=False),
                        nn.Conv2d(in_channels=self.in_channel, out_channels=out_, kernel_size=(1,1)),
                        )
                        )
                else:
                    self.convs.append(nn.Conv2d(in_channels=self.in_channel,out_channels=out_,kernel_size=kernel_size, stride=1))
        self.outs = []
        
    # def channel_shuffle(self,x, groups):
    #     """channel shuffle operation
    #     Args:
    #         x: input tensor
    #         groups: input branch number
    #     """

    #     batch_size, channels, height, width = x.size()
    #     channels_per_group = int(channels // groups)

    #     x = x.view(batch_size, groups, channels_per_group, height, width)
    #     x = x.transpose(1, 2).contiguous()
    #     x = x.view(batch_size, -1, height, width)

    #     return x

    def forward(self,x):
        
        x = torch.concat([conv(x) for conv in self.convs],dim = 1)
        # x = self.conv1x1(x)
        # x = self.channel_shuffle(x, 3) 
        # x = self.conv1x1(x)
        if self.is_ECABlock:
            x = self.ECABlock(x)
        x = self.batchNorm2d(x)
        x = F.relu(x,inplace=True)
        # print(x.shape[1],'\t',self.out_channel,'\t',self.in_image_size,'\t',self.in_channel,'\t',self.out_channels)
        # x = self.batchNorm2d(x)
        # x = F.relu(x)
        # print(x.shape)
        return x  

    def get_parameters(self):
        parameter = 0
        for out_, kernel_size in zip(self.out_channels,self.kernel_sizes):
            if(out_==0):
                continue
            elif kernel_size>1:
                parameter += (self.in_channel*(kernel_size**2)+self.in_channel*out_)
            elif kernel_size==1:
                parameter += self.in_channel*out_
            
            # print(parameter)
        if self.is_ECABlock:
            parameter += sum([param.nelement() for param in self.ECABlock.parameters()])
        return parameter
    # 计算flops
    def get_flops(self):
        flops = 0
        for out_channel, kernel_size in zip(self.out_channels,self.kernel_sizes):
            flops += 2*(self.in_channel*(kernel_size**2)*out_channel)*self.in_image_size**2
        return flops 


# 深度可分离卷积
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size=3,in_image_size=32):
        super().__init__()
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.kernel_size = kernel_size
        self.pairs = {'3':1,'5':2,'7':3,'1':0}
        self.in_image_size = in_image_size
        self.depthwise = nn.Conv2d(in_channel, in_channel, kernel_size, stride=1, padding=self.pairs[str(self.kernel_size)], groups=in_channel, bias=False)
        self.pointwise = nn.Conv2d(in_channel, out_channel, kernel_size=1,stride=1,padding=0, bias=False)
        # self.relu = nn.ReLU()
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        # x = self.relu(x)
        return x
    # 计算参数
    def get_parameters(self):
        depthwise_ = (self.kernel_size**2)*self.in_channel*self.out_channel
        pointwise_ = self.in_channel*self.out_channel
        return depthwise_+pointwise_
    # 计算flops
    def get_flops(self):
        depthwise_ = 2*(self.in_channel*(self.kernel_size**2)*self.out_channel)*self.in_image_size**2
        pointwise_ = 2*(self.in_channel*self.out_channel)*self.in_image_size**2
        return depthwise_+pointwise_

class unit(nn.Module):
    def __init__(self,in_channel,out_channel,kernel_size=3,in_image_size=32):
        super().__init__()
        self.pairs = {'3':1,'5':2,'7':3,'1':0}
        self.in_channel = in_channel
        self.in_image_size = in_image_size
        self.out_channel = out_channel
        self.kernel_size = kernel_size
        self.Layers = nn.Sequential(
            nn.Conv2d(in_channels=self.in_channel,out_channels=self.out_channel,kernel_size=self.kernel_size,padding=int(self.pairs[str(self.kernel_size)]),bias=True),
            nn.BatchNorm2d(self.out_channel),
            nn.ReLU()
        )
    def forward(self,x):
        out = self.Layers(x)
        # print(out.shape)
        return out
    
    def get_parameter(self):
        return (1+(self.kernel_size**2)*self.in_channel)*self.out_channel
    
    def get_flops(self):
        return 2*(self.in_channel*(self.kernel_size**2)*self.out_channel)*self.in_image_size**2
        

# OPS = ['+c3','+c3','&c5','&c5']
class CModel(nn.Module):
    def __init__(self,matrixs,rates,out_channels,opt:myOption,down_sample=2):
        super().__init__()
        self.num_classes = opt.num_classes
        self.out_channels = out_channels
        self.image_size = opt.input_image_size
        self.down_sample = down_sample
        self.length = len(matrixs)
        self.matrixs = matrixs
        self.pool_layer = nn.AvgPool2d((2,2),stride=2)
        self.layers = []
        self.conv2ds = []
       
        self.rates = rates
        self.rate_image = 1
        assert len(matrixs) == len(rates)
        
        self.down_sample_index = list(range(len(self.matrixs)-1,0,-int(len(self.matrixs)/down_sample)))
        if self.image_size == 32:
            # PreLayer for image_size = 32
            self.layers.append(nn.Sequential(
                nn.Conv2d(3, self.out_channels[0],(1,1)),
                nn.BatchNorm2d(self.out_channels[0]),
                nn.ReLU(inplace=True) 
            ))
        # PreLayer for image_size = 224
        elif self.image_size == 224:
            self.layers.append(nn.Sequential(
                nn.Conv2d(kernel_size=3, in_channels=3,out_channels=self.out_channels[0],stride=2,padding=1),
                nn.BatchNorm2d(self.out_channels[0]),
                nn.ReLU(inplace=True),
                nn.Conv2d(kernel_size=3, in_channels=self.out_channels[0],out_channels=self.out_channels[0],stride=2,padding=1),
                nn.BatchNorm2d(self.out_channels[0]),
                nn.ReLU(inplace=True) 
            ))
        for index,(matrix,rate) in enumerate(zip(self.matrixs,self.rates)):
            if(index in self.down_sample_index):
                self.rate_image = self.rate_image*2
            
            if(index==0):
                # print(self.image_size/self.rate)
                cell = Cell(matrix = matrix,
                            in_channel=self.out_channels[index],
                            mid_channel=self.out_channels[index],
                            out_channel=self.out_channels[index+1],
                            in_image_size=self.image_size/self.rate_image,
                            rates=rate).to(device)

            elif(index != len(self.matrixs)-1 and index!=0):
                # print(self.image_size/self.rate)
                cell = Cell(matrix = matrix,
                            in_channel=self.out_channels[index],
                            mid_channel=self.out_channels[index],
                            out_channel=self.out_channels[index+1],
                            in_image_size=self.image_size/self.rate_image,
                            rates=rate).to(device)

            else:
                # print(self.image_size/self.rate)
                cell = Cell(matrix = matrix,
                            in_channel=self.out_channels[index],
                            mid_channel=self.out_channels[index],
                            out_channel=self.out_channels[index],
                            in_image_size=self.image_size/self.rate_image,
                            rates=rate).to(device)

            
            if(index in self.down_sample_index):
                pool = nn.AvgPool2d((2,2),stride=2)
                self.layers.append(pool)
            self.conv2ds.append(cell)
            self.layers.append(cell)
            
        # expand layer
        # self.expand = nn.Sequential(
            
        #     nn.Conv2d(self.out_channels[-1], 512,1),
        #     nn.BatchNorm2d(512),
        #     nn.ReLU()
        # )
        # self.layers.append(self.expand)

        self.layers = nn.Sequential(*(self.layers))
        # Full Connection Layer
        self.Linear = nn.Sequential(
            # nn.Linear(in_features=512, out_features=self.num_classes),
            
            # nn.Linear(in_features=self.out_channels[-1], out_features=self.out_channels[-1]*2),
            # nn.Dropout(0.2),
            # nn.Linear(in_features=self.out_channels[-1]*2, out_features=self.num_classes),
            nn.Conv2d(in_channels=self.out_channels[-1],out_channels=self.out_channels[-1]*2,kernel_size=1),
            nn.BatchNorm2d(self.out_channels[-1]*2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=self.out_channels[-1]*2,out_channels=self.num_classes,kernel_size=1),
        )
       
      
        
         
    def forward_pre_GAP(self,x):
        for index,layer in enumerate(self.layers):
            x = layer(x) 
            # x = self.pool_layer(x)
            # x = nn.AvgPool2d((2,2),stride=2,padding=1)(x)
        # x = F.adaptive_avg_pool2d(x, output_size=(4,4))
   
        # x = torch.flatten(x, 1)
        # x = self.Linear(x)

        return x

    def forward(self,x):
        for index,layer in enumerate(self.layers):
            x = layer(x)
            # print(index, x.shape)
            # x = self.pool_layer(x)
            # x = nn.AvgPool2d((2,2),stride=2,padding=1)(x)
        x = F.adaptive_avg_pool2d(x, output_size=(1,1))  
        x = self.Linear(x) 
        x = x.view(x.size(0), -1)
        return x

    def get_parameters(self):
        parameters = 0
        parameters += 32*self.out_channels[0]
        for cell in self.conv2ds:
            # print(cell.get_parameters())
            parameters += cell.get_parameters()
        parameters += self.out_channels[-1]*(self.out_channels[-1])*2 + self.num_classes*self.out_channels[-1]*2
        return parameters

    def get_flops(self):
        flops = 0
        for cell in self.conv2ds:
            flops = cell.get_flops()
        flops += 2*self.out_channels[-1]*self.num_classes
        return flops


class OutCell(nn.Module):
    def __init__(self,in_channel,num_class=10):
        super().__init__()
        self.Layers = nn.Sequential(
            nn.Conv2d(in_channels=in_channel,out_channels=num_class,kernel_size=1),
            nn.AdaptiveAvgPool2d((1,1)),
            nn.Softmax(dim=1)
        )

    def forward(self,x):
        x = self.Layers(x)
        x = torch.squeeze(x)
        return x 
        



# nas-bench style construct
class Cell(nn.Module):
    def __init__(self,in_channel,mid_channel,out_channel,matrix,rates,kernel_sizes=[1,3,5],in_image_size:int=32):
        super().__init__()
        self.matrix = matrix
        self.in_image_size = in_image_size
        self.pairs = {'3':3,'5':5,'1':1,'7':7}
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.mid_channel = mid_channel
        self.kernel_sizes = kernel_sizes
        self.rates = rates
        # print(self.in_channel,'\t',self.mid_channel,'\t',self.out_channel,self.in_image_size)
        self.Units = nn.ModuleList()
        self.outs = {}
        self.record = []
        # 规定通道数目
        for index in range(self.matrix.shape[0]):
            # print(self.rates[index])
            if(index ==0):
                self.Units.append(FlexibleConV(in_channel=self.in_channel,out_channel=self.mid_channel,in_image_size=self.in_image_size,kernel_sizes=self.kernel_sizes,rates=self.rates[index]))
                # self.Units.append(unit(self.in_channel,self.mid_channel,kernel_size=self.pairs[i[2]],in_image_size=self.in_image_size))
            elif(index == self.matrix.shape[0]-1 and index!=0):
                self.Units.append(FlexibleConV(in_channel=self.mid_channel,out_channel=self.out_channel,in_image_size=self.in_image_size,kernel_sizes=self.kernel_sizes,rates=self.rates[index]))
               
            else:
                self.Units.append(FlexibleConV(in_channel=self.mid_channel,out_channel=self.mid_channel,in_image_size=self.in_image_size,kernel_sizes=self.kernel_sizes,rates=self.rates[index]))
                # self.Units.append(unit(in_channel=self.mid_channel,out_channel=self.mid_channel,kernel_size=self.pairs[i[2]],in_image_size=self.in_image_size))
        
        # 记录每个点的入度
        for col in range(self.matrix.shape[0]):
            t = []
            for row in range(0,col):
                if(self.matrix[row][col]==1):
                    t.append(row)
            self.record.append(t)
        # print(self.record)   
        # print(self.out_channel)         

    def forward(self,x):
        self.outs['0'] = self.Units[0](x)
        for node in range(1,len(self.record)):
            seq = self.record[node]
            t = self.outs[str(seq[0])]
            # 处理连接情况
            for i in range(1,len(seq)):
                t = t + self.outs[str(seq[i])]
            
            self.outs[str(node)] = self.Units[node](t)
        return self.outs[str(node)]
    
    def get_parameters(self):
        parameters = 0
        for unit in self.Units:
            # c = FlexibleConV()
            # print(unit.get_parameters(),unit.rates)
            parameters = parameters + unit.get_parameters()
        return parameters
    
    def get_flops(self):
        flops = 0
        for unit in self.Units:
            flops = flops + unit.get_flops()
        return flops



if __name__ == '__main__':
    a = FlexibleConV(32,32,[1,3,5],rates=[0.8125, 0.  ,   0.1875])
    b = FlexibleConV(32,32,[1,3,5],rates=[0.3125, 0.  ,   0.6875])
    print(a.get_parameters(),b.get_parameters())



    

    
   