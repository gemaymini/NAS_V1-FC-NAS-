#test.py
#!/usr/bin/env python3
from torchvision.models import densenet121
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

    describe = "Param:1.4843M-Scale-D:3-W:2-Index:20"

    a = torch.load("/home/meihongtao/data/NAS-DEMO/patent_exp/record/saved/ckpt-CIFAR100-{}.pth".format(describe))
    transforms_normalize =  transforms.Normalize((0.5070751592371323, 0.48654887331495095, 0.4409178433670343),
                        (0.2673342858792401, 0.2564384629170883, 0.27615047132568404))
    val_data = datasets.CIFAR100(
                root=a["opt"].data_dir,
                train=False,
                download=False,
                transform = transforms.Compose([transforms.ToTensor(),transforms_normalize]))
    cifar100_test_loader = DataLoader(val_data, batch_size=4,num_workers=1)
    
    classes = ('apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle',
           'bicycle', 'bottle', 'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel',
           'can', 'castle', 'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock',
           'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur',
           'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster',
           'house', 'kangaroo', 'keyboard', 'lamp', 'lawn_mower', 'leopard', 'lion',
           'lizard','lobster','man','maple_tree','motorcycle','mountain','mouse',
          'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear',
           'peacock', 'pen', 'pencil', 'penguin', 'pineapple', 'plane', 'plate',
           'poppy', 'porcupine', 'possum', 'rabbit', 'raccoon', 'ray', 'road',
           'rocket', 'rose','sea','seal','shark','shrew','skunk','snail','snake',
          'spider','squirrel','streetcar','sunflower','sweet_pepper','table',
           'tank', 'telephone', 'television', 'tiger', 'tractor', 'train', 'trout',
           'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman',
           'worm')
    
    dataiter = iter(cifar100_test_loader)
    images, labels = dataiter.__next__()
    images, labels = images[-1].unsqueeze(0), labels[-1]
    model = torch.load("/home/meihongtao/data/NAS-DEMO/patent_exp/resnet.pth")
    # num_ftrs = model.classifier.in_features
    # model.classifier = torch.nn.Linear(num_ftrs, len(classes))
    

    model.to("cuda")
    model.eval()
    with torch.no_grad():
        images = images.to("cuda")
        outputs = model(images)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        print(probabilities)
    _, predicted = torch.max(outputs, 1)
    print(_)
    import numpy as np
    images = images.to("cpu")
    fig = plt.figure(figsize=(5, 5))
    for i in range(images.size()[0]):
        sub = fig.add_subplot(1, 1, i+1)
        img = images[i].numpy().transpose((1, 2, 0))
        mean = np.array([0.5071, 0.4867, 0.4408])
        std = np.array([0.2675, 0.2565, 0.2761])
        img = std * img + mean
        img = np.clip(img, 0, 1)
        sub.imshow(img)
        sub.set_title(f'{classes[predicted[i]]} {max(probabilities[i]):.2f}')
        sub.axis('off')

    plt.savefig("/home/meihongtao/data/NAS-DEMO/patent_exp/resnet.png",dpi=500)
    
