from audioop import bias
from math import fabs
import os,sys
import torch
from torch import nn
# 首先定义一个卷积块，其顺序是bn->relu->conv

# class DensenetBlock(nn.Module):
#     def __init__(self,in_channel,out_channel,num_layer=3) -> None:
#         super().__init__()
#         self.in_channel = in_channel 
#         self.out_channel = out_channel
#         self.num_layer = num_layer
#         self.layers = nn.Sequential()
#         for i in range(0,self.num_layer-1):
#             self.layers.append(ConvBlock(self.in_channel,self.out_channel,3))
#             self.in_channel += out_channel
#         self.layers.append(ConvBlock(self.in_channel,self.out_channel,3))

#     def forward(self,x):
#         for layer in self.layers:
#             out = layer(x)
#             x = torch.cat((out,x),dim=1)
#         return x

# keep dimension is equal
kernel_padding_pair = {3:1,5:2,7:3}



class ConvBlock(nn.Module):
    def __init__(self,in_channel,out_channel,kernel_size=3) -> None:
        super().__init__()
        self.type = 1
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.kernel_size = kernel_size

        self.layer = nn.Sequential(
            nn.BatchNorm2d(in_channel),
            nn.ReLU(True),
            nn.Conv2d(self.in_channel,
                        self.out_channel,
                        self.kernel_size,
                        padding=kernel_padding_pair[self.kernel_size],
                        bias=False)
        )

    def forward(self,x):
        x = self.layer(x)
        return x

class PoolBlock(nn.Module):
    def __init__(self,type,kernel_size) -> None:
        super().__init__()
        self.type = type
        self.kernel_size = kernel_size
        if(type=="max"):
            self.layer = nn.MaxPool2d(self.kernel_size)
        else:
            self.layer = nn.AvgPool2d(self.kernel_size)

class DensenetBlock(nn.Module):
    def __init__(self, in_channel, growth_rate, num_layers=3,kernel_size=3)-> None:
        super(DensenetBlock, self).__init__()
        self.type= 2
        block = []
        self.in_channel = in_channel
        self.kernel_size = kernel_size
        self.out_channel = growth_rate
        self.TransitionBlock = TransitionBlock(self.in_channel+(num_layers)*growth_rate,growth_rate)
        for i in range(num_layers):
            block.append(ConvBlock(self.in_channel, growth_rate,self.kernel_size))
            self.in_channel += growth_rate
        self.net = nn.Sequential(*block)

    def forward(self, x):
        for layer in self.net:
            out = layer(x)
            x = torch.cat((out, x), dim=1)
        x = self.TransitionBlock(x)
        return x

class InputBlock(nn.Module):
    def __init__(self,in_channel,out_channel,kernel_size=3):
        super(InputBlock, self).__init__()
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.kernel_size = kernel_size
        self.layer = nn.Sequential(
            nn.BatchNorm2d(in_channel),
            nn.ReLU(True),
            nn.Conv2d(self.in_channel,
                        self.out_channel,
                        self.kernel_size,
                        padding=kernel_padding_pair[self.kernel_size],
                        bias=False)
        ) 
        

    def forward(self, x):
        return self.layer(x)

class OutputBlock(nn.Module):
    def __init__(self,in_channel,n_class):
        super(OutputBlock, self).__init__()
        self.in_channel = in_channel
        self.n_class = n_class
        self.layer = nn.Sequential(
            nn.Linear(32*32*self.in_channel,self.n_class),
            # nn.Flatten(self.in_channel*self.out_channel,1),  
        )

    def forward(self, x):
        x = x.view(-1,32*32*self.in_channel)
        return self.layer(x)

class TransitionBlock(nn.Module):
    def __init__(self,input_channel,output_channel):
        self.type= 4
        super(TransitionBlock, self).__init__()
        trans_layer = nn.Sequential(
            nn.BatchNorm2d(input_channel),
            nn.ReLU(True),
            nn.Conv2d(input_channel, output_channel, 1),
            # nn.AvgPool2d(2, 2)
        )
        self.net=trans_layer

    def forward(self, x):
        out=self.net(x)
        return out

class ResidualBlock(nn.Module):
    def __init__(self, in_channel, out_channel, stride=1,kernel_size=3):
        super(ResidualBlock, self).__init__()
        self.type= 3
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.kernel_size = kernel_size
        self.left = nn.Sequential(
            ConvBlock(self.in_channel,self.out_channel,self.kernel_size),
            ConvBlock(self.out_channel,self.out_channel,self.kernel_size),
            ConvBlock(self.out_channel,self.out_channel,self.kernel_size),
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or self.in_channel != self.out_channel:
            self.shortcut = nn.Sequential(
                ConvBlock(self.in_channel,self.out_channel)
            )

    def forward(self, x):
        out = self.left(x)
        out += self.shortcut(x)
        return out

if __name__ == '__main__':
    a = DensenetBlock(3,3)
    print(a.out_channel)