#test.py
#!/usr/bin/env python3

import sys
sys.path.append('/home/meihongtao/data/NAS-DEMO')


import argparse
import io
from matplotlib import pyplot as plt
from pydantic import BaseModel
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
from torchvision import transforms
from Model.Construct_nasbench_style import CModel
# from torch.utils.data import DataLoader

# from conf import settings
# from utils import get_network, get_test_dataloader

class myManager(BaseModel):
    top1: float = 0
    top3: float = 0
    top5: float = 0
    loss: float = 0
    time: float = 0

def accuracy(output, target, topk=(1, )):       
    # output.shape (bs, num_classes), target.shape (bs, )
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(float(correct_k.mul_(100.0 / batch_size)))
        return res

def validate(val_loader, model, criterion, opt, epoch='N/A'):
   
    # criterion = nn.CrossEntropyLoss()
    # switch to evaluate mode

    count = len(val_loader.dataset)
    print(count)
    corrects = [0,0,0]
    total_loss = 0
    info = {}
    
    model.eval()
    with torch.no_grad():
        for batch, (x, y) in enumerate(val_loader):
            x = x.to("cuda")
            y = y.to("cuda")
            transformed_y = y
            
            pred = model(x)
            # loss
            # loss = criterion(pred,transformed_y)
            # total_loss += loss.item()
            # 计算top 1 3 5
            topks_epoch = accuracy(pred,y,topk=(1,3,5))
            n_ = pred.shape[0]
            corrects[0] += topks_epoch[0]*n_
            corrects[1] += topks_epoch[1]*n_
            corrects[2] += topks_epoch[2]*n_


            # if(batch % opt.print_freq ==0):
            #     logging.info("Validate epoch:{}, batch:{} top1:{:4g}, top3:{:4g}, top5:{:4g}, loss:{}".format(
            #         epoch,batch+1,topks_epoch[0],topks_epoch[1],topks_epoch[2],loss.item()))


    
    info = myManager(   top1=corrects[0]/count,
                        top3=corrects[1]/count,
                        top5=corrects[2]/count,
                        loss=total_loss/len(val_loader),
                        time=0)
    return info

if __name__ == '__main__':

    # parser = argparse.ArgumentParser()
    # parser.add_argument('-net', type=str, required=True, help='net type')
    # parser.add_argument('-weights', type=str, required=True, help='the weights file you want to test')
    # parser.add_argument('-gpu', action='store_true', default=False, help='use gpu or not')
    # parser.add_argument('-b', type=int, default=16, help='batch size for dataloader')
    # args = parser.parse_args()

    # net = get_network(args)

    describe = ["1x1",'3x3','5x5','ori']
    for des in describe:
        a = torch.load("/home/meihongtao/data/NAS-DEMO/extra_exp/we_influence/records/saved/ckpt-{}-CIFAR100-5.pth".format(des))
        transforms_normalize =  transforms.Normalize((0.5070751592371323, 0.48654887331495095, 0.4409178433670343),
                        (0.2673342858792401, 0.2564384629170883, 0.27615047132568404))
    # val_data = datasets.CIFAR10(
    #             root=a["opt"].data_dir,
    #             train=False,
    #             download=False,
    #             transform = transforms.Compose([transforms.ToTensor(),transforms_normalize]))
    # cifar100_test_loader = DataLoader(val_data, batch_size=64,num_workers=8)

        # print(a.keys())
        print(a["top1"])
    # model = torch.load("/home/meihongtao/data/NAS-DEMO/extra_exp/we_influence/records/saved/CModel-{}-CIFAR10.pth".format(describe))
    # total_params1 = sum(p.numel() for p in model.parameters())
    # print(model.out_channels)
    # print(total_params1)
    # model =  model.eval()
    # model = torch.load(a["net"])
#     print(a["net"].keys())
#     print(
# model.state_dict().keys())
    # b = a["net"]
    # torch.load(b)
    # model.load_state_dict(b)
    # print(net)
    # net.eval()

    # correct_1 = 0.0
    # correct_5 = 0.0
    # total = 0
    # info = validate(cifar100_test_loader,model,None,None)
    # print(info)
    # with torch.no_grad():
    #     for n_iter, (image, label) in enumerate(cifar100_test_loader):
    #         print("iteration: {}\ttotal {} iterations".format(n_iter + 1, len(cifar100_test_loader)))

    #         # if args.gpu:
    #         image = image.cuda()
    #         label = label.cuda()
    #         print('GPU INFO.....')
    #         print(torch.cuda.memory_summary(), end='')

            
    #         output = model(image)
    #         _, pred = output.topk(5, 1, largest=True, sorted=True)

    #         label = label.view(label.size(0), -1).expand_as(pred)
    #         correct = pred.eq(label).float()

    #         #compute top 5
    #         correct_5 += correct[:, :5].sum()

    #         #compute top1
    #         correct_1 += correct[:, :1].sum()

    
    # print('GPU INFO.....')
    # print(torch.cuda.memory_summary(), end='')

    # print()
    # print("Top 1 err: ", 1 - correct_1 / len(cifar100_test_loader.dataset))
    # print("Top 5 err: ", 1 - correct_5 / len(cifar100_test_loader.dataset))
    # print(correct_1 / len(cifar100_test_loader.dataset))
    # print("Parameter numbers: {}".format(sum(p.numel() for p in model.parameters())))
