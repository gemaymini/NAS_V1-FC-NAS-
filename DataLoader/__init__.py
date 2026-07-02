import os,sys
sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
from torchvision import transforms
from utils.global_utils import myOption
import PIL
import numpy as np
from utils.seed_config import setup_seed
# from torchvision.transforms import *

from PIL import Image
import random,math
from DataLoader.autoaugment import CIFAR10Policy,ImageNetPolicy


class Cutout(object):
    """Randomly mask out one or more patches from an image.

    Args:
        n_holes (int): Number of patches to cut out of each image.
        length (int): The length (in pixels) of each square patch.
    """
    def __init__(self, n_holes, length):
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img):
        """
        Args:
            img (Tensor): Tensor image of size (C, H, W).
        Returns:
            Tensor: Image with n_holes of dimension length x length cut out of it.
        """
        h = img.size(1)
        w = img.size(2)

        mask = np.ones((h, w), np.float32)

        for n in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)

            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)

            mask[y1: y2, x1: x2] = 0.

        mask = torch.from_numpy(mask)
        mask = mask.expand_as(img)
        img = img * mask

        return img

class RandomErasing(object):
    '''
    Class that performs Random Erasing in Random Erasing Data Augmentation by Zhong et al. 
    -------------------------------------------------------------------------------------
    probability: The probability that the operation will be performed.
    sl: min erasing area
    sh: max erasing area
    r1: min aspect ratio
    mean: erasing value
    -------------------------------------------------------------------------------------
    '''
    def __init__(self, probability = 0.5, sl = 0.02, sh = 0.4, r1 = 0.3, mean=[0.4914, 0.4822, 0.4465]):
        self.probability = probability
        self.mean = mean
        self.sl = sl
        self.sh = sh
        self.r1 = r1
       
    def __call__(self, img):

        if random.uniform(0, 1) > self.probability:
            return img

        for attempt in range(100):
            area = img.size()[1] * img.size()[2]
       
            target_area = random.uniform(self.sl, self.sh) * area
            aspect_ratio = random.uniform(self.r1, 1/self.r1)

            h = int(round(math.sqrt(target_area * aspect_ratio)))
            w = int(round(math.sqrt(target_area / aspect_ratio)))

            if w < img.size()[2] and h < img.size()[1]:
                x1 = random.randint(0, img.size()[1] - h)
                y1 = random.randint(0, img.size()[2] - w)
                if img.size()[0] == 3:
                    img[0, x1:x1+h, y1:y1+w] = self.mean[0]
                    img[1, x1:x1+h, y1:y1+w] = self.mean[1]
                    img[2, x1:x1+h, y1:y1+w] = self.mean[2]
                else:
                    img[0, x1:x1+h, y1:y1+w] = self.mean[0]
                return img

        return img



class Lighting(object):
    """Lighting noise(AlexNet - style PCA - based noise)"""

    def __init__(self, alphastd, eigval, eigvec):
        self.alphastd = alphastd
        self.eigval = eigval
        self.eigvec = eigvec

    def __call__(self, img):
        if self.alphastd == 0:
            return img

        alpha = img.new().resize_(3).normal_(0, self.alphastd)
        rgb = self.eigvec.type_as(img).clone() \
            .mul(alpha.view(1, 3).expand(3, 3)) \
            .mul(self.eigval.view(1, 3).expand(3, 3)) \
            .sum(1).squeeze()

        return img.add(rgb.view(3, 1, 1).expand_as(img))
    

_IMAGENET_PCA = {
    'eigval': torch.Tensor([0.2175, 0.0188, 0.0045]),
    'eigvec': torch.Tensor([
        [-0.5675, 0.7192, 0.4009],
        [-0.5808, -0.0045, -0.8140],
        [-0.5836, -0.6948, 0.4203],
    ])
}
lighting_param = 0.1


# CIFAR10_transform_train = transforms.Compose([
#     # transforms.RandomCrop(32, padding=4),
#     # transforms.RandomHorizontalFlip(),
#     # transforms.RandomRotation(15),
#     transforms.ToTensor(),
#     transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
#     # RandomErasing(probability = 0.5, sh = 0.4, r1 = 0.3, )
# ])

# CIFAR10_transform_test = transforms.Compose([
#     transforms.ToTensor(),
#     transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
# ])

# CIFAR100_transform_train = transforms.Compose([
#         transforms.RandomCrop(32, padding=4),
#         transforms.RandomHorizontalFlip(),
#         transforms.RandomRotation(15),
#         transforms.ToTensor(),
#         transforms.Normalize((0.5070751592371323, 0.48654887331495095, 0.4409178433670343),
#                     (0.2673342858792401, 0.2564384629170883, 0.27615047132568404)),
#         # RandomErasing(probability = 0.5, sh = 0.4, r1 = 0.3, )
#     ])

# CIFAR100_transform_test = transforms.Compose([
#         transforms.ToTensor(),
#         transforms.Normalize((0.5070751592371323, 0.48654887331495095, 0.4409178433670343),
#          (0.2673342858792401, 0.2564384629170883, 0.27615047132568404))
#     ])





def get_data(opt:myOption):
    data_loader_info = {}
    training_data = None
    val_data = None
    
    # 设置随机数种子
    seed = opt.magic_number
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    if("CIFAR" in opt.dataset):
        transforms_normalize =  transforms.Normalize((0.5070751592371323, 0.48654887331495095, 0.4409178433670343),
                        (0.2673342858792401, 0.2564384629170883, 0.27615047132568404))
        
        Transforms_list = []

        if opt.augmentation:
            
        
            Transforms_list.extend([transforms.RandomCrop(32, padding=4)])

            autoaugment_policy = CIFAR10Policy()

            Transforms_list.extend([transforms.RandomHorizontalFlip(),
                                transforms.RandomRotation(15), 
                                autoaugment_policy,
                                transforms.ToTensor(),
                                transforms_normalize])
        else:
            
            Transforms_list.extend([transforms.ToTensor(),transforms_normalize])

        if opt.random_erase:
            Transforms_list.extend([RandomErasing(probability = 0.5, sh = 0.4, r1 = 0.3, )])
        
        if opt.cutout:
            Transforms_list.extend([Cutout(1,8)])
        
        transformer = transforms.Compose(Transforms_list)

        if opt.dataset == "CIFAR100":
            training_data = datasets.CIFAR100(
                root=opt.data_dir,
                train=True,
                download=True,
                transform = transformer,)

            val_data = datasets.CIFAR100(
                root=opt.data_dir,
                train=False,
                download=True,
                transform = transforms.Compose([transforms.ToTensor(),transforms_normalize]))



        if opt.dataset == 'CIFAR10':
            training_data = datasets.CIFAR10(
            root=opt.data_dir,
            train=True,
            download=False,
            transform = transformer)
            # Download test data from open datasets.
            val_data = datasets.CIFAR10(
                root=opt.data_dir,
                train=False,
                download=False,
                transform = transforms.Compose([transforms.ToTensor(),transforms_normalize]))
            
   
        # training_data , test_data = torch.utils.data.random_split(training_data, [int(len(training_data)*0.8),int(len(training_data)*0.2)])
        train_dataloader = DataLoader(training_data, batch_size=opt.batch_size,num_workers=opt.num_workers)
        val_dataloader = DataLoader(val_data, batch_size=64,num_workers=opt.num_workers)
    
        data_loader_info["train_loader"] = train_dataloader
        data_loader_info["val_loader"] = val_dataloader
    
    if("IMAGENET" in opt.dataset):
        print("in")
        

        transforms_normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        input_image_size = 224
        resize_image_size = int(math.ceil(input_image_size / 0.875))
        transform_list = [transforms.RandomResizedCrop(input_image_size, interpolation=PIL.Image.BICUBIC),
                              transforms.RandomHorizontalFlip(),
                              ImageNetPolicy(),
                              transforms.ToTensor(),
                              Lighting(lighting_param, _IMAGENET_PCA['eigval'], _IMAGENET_PCA['eigvec']),
                              transforms_normalize]
        train_data = datasets.ImageFolder("/home/meihongtao/data/imageNet/train", transform=transforms.Compose(transform_list))
        val_data = datasets.ImageFolder("/home/meihongtao/data/imageNet/val", transform=transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms_normalize,
            ]))

        train_dataloader = DataLoader(train_data, batch_size=opt.batch_size,num_workers=opt.num_workers,shuffle=True,pin_memory=True)
        val_dataloader = DataLoader(val_data, batch_size=64,num_workers=opt.num_workers,shuffle=True,pin_memory=True)

        data_loader_info["train_loader"] = train_dataloader
        data_loader_info["val_loader"] = val_dataloader

    return data_loader_info