import os, sys, copy, time, logging
from pydantic import BaseModel
import torch
from torch import nn
from utils.global_utils import P
import torch.nn.functional as F
import torch.nn.init as init
import torch.optim as optim
from torch.optim.lr_scheduler import _LRScheduler
import DataLoader
from utils.global_utils import myOption
import utils.global_utils as global_utils
from utils.seed_config import setup_seed
from torch.cuda.amp import autocast,GradScaler
from torchvision.models import resnet18,resnet50
from torch.utils.tensorboard import SummaryWriter


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
scaler = GradScaler()

import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class WarmUpLR(_LRScheduler):
    """warmup_training learning rate scheduler
    Args:
        optimizer: optimzier(e.g. SGD)
        total_iters: totoal_iters of warmup phase
    """
    def __init__(self, optimizer, total_iters, last_epoch=-1):

        self.total_iters = total_iters
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        """we will use the first m batches, and set the learning
        rate to base_lr * m / total_iters
        """
        return [base_lr * self.last_epoch / (self.total_iters + 1e-8) for base_lr in self.base_lrs]



class myManager(BaseModel):
    top1: float = 0
    top3: float = 0
    top5: float = 0
    loss: float = 0
    time: float = 0


def accuracy(output, target, topk=(1, )):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.reshape(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res

# 训练技巧 Tricks
def mixup(input, target, alpha=0.2):
    gamma = np.random.beta(alpha, alpha)
    # target is onehot format!
    perm = torch.randperm(input.size(0))
    perm_input = input[perm]
    perm_target = target[perm]
    return input.mul_(gamma).add_(1 - gamma, perm_input), target.mul_(gamma).add_(1 - gamma, perm_target)


def one_hot(y, num_classes, smoothing_eps=None):
    if smoothing_eps is None:
        one_hot_y = F.one_hot(y, num_classes).float()
        return one_hot_y
    else:
        one_hot_y = F.one_hot(y, num_classes).float()
        v1 = 1 - smoothing_eps + smoothing_eps / float(num_classes)
        v0 = smoothing_eps / float(num_classes)
        new_y = one_hot_y * (v1 - v0) + v0
        return new_y

def cross_entropy(logit, target):
    # target must be one-hot format!!
    prob_logit = F.log_softmax(logit, dim=1)
    loss = -(target * prob_logit).sum(dim=1).mean()
    return loss

def my_checkpoint(opt:myOption,net,val_info,save_desc):
    print('Saving..','\t',val_info.top1)
    state = {
        'opt':opt,
        # 'net': net,
        'top1': val_info.top1,
        'top3':val_info.top3,
        'top5':val_info.top5,
        'matrixs':net.matrixs,
        'rates':net.rates,
        'out_channels':net.out_channels

    }
    # if not os.path.isdir('checkpoint'):
    #     os.mkdir('checkpoint')
    params = net.get_parameters()/(1024**2)
    if os.path.exists(os.path.join(opt.save_dir,"saved","ckpt-{}.pth".format(save_desc))):
        old_info = torch.load(os.path.join(opt.save_dir,"saved","ckpt-{}.pth".format(save_desc)))
        if(state['top1']>old_info["top1"]):
            torch.save(state, os.path.join(opt.save_dir,"saved","ckpt-{}.pth".format(save_desc)))
            torch.save(net, os.path.join(opt.save_dir,"saved","CModel-{}.pth".format(save_desc)))
    else:
        torch.save(state, os.path.join(opt.save_dir,"saved","ckpt-{}.pth".format(save_desc)))
        torch.save(net, os.path.join(opt.save_dir,"saved","CModel-{}.pth".format(save_desc)))

def init_model(model, opt, argv):
    if hasattr(opt, 'weight_init') and opt.weight_init == 'xavier':
        network_weight_xavier_init(model)
    elif hasattr(opt, 'weight_init') and opt.weight_init == 'MSRAPrelu':
        network_weight_MSRAPrelu_init(model)
    elif hasattr(opt, 'weight_init') and opt.weight_init == 'stupid':
        network_weight_stupid_init(model)
    elif hasattr(opt, 'weight_init') and opt.weight_init == 'zero':
        network_weight_zero_init(model)
    elif hasattr(opt, 'weight_init') and opt.weight_init == '01':
        network_weight_01_init(model)
    elif hasattr(opt, 'weight_init') and opt.weight_init == 'custom':
        assert hasattr(model, 'init_parameters')
        model.init_parameters()
    elif hasattr(opt, 'weight_init') and opt.weight_init == 'None':
        logging.info('Warning!!! model loaded without initialization !')
    else:
        raise ValueError('Unknown weight_init')

    if hasattr(opt, 'bn_momentum') and opt.bn_momentum is not None:
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.momentum = opt.bn_momentum

    if hasattr(opt, 'bn_eps') and opt.bn_eps is not None:
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eps = opt.bn_eps

    return model


def split_weights(net):
    """split network weights into to categlories,
    one are weights in conv layer and linear layer,
    others are other learnable paramters(conv bias,
    bn weights, bn bias, linear bias)
    Args:
        net: network architecture
    Returns:
        a dictionary of params splite into to categlories
    """

    decay = []
    no_decay = []

    for m in net.modules():
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
            decay.append(m.weight)

            if m.bias is not None:
                no_decay.append(m.bias)

        else:
            if hasattr(m, 'weight'):
                no_decay.append(m.weight)
            if hasattr(m, 'bias'):
                no_decay.append(m.bias)

    assert len(list(net.parameters())) == len(decay) + len(no_decay)

    return [dict(params=decay), dict(params=no_decay, weight_decay=0)]



# 获取优化器
def get_optimizer(model, opt):
    # params = split_weights(model)
    params = model.parameters()
    if opt.optimizer == 'sgd':
        optimizer = torch.optim.SGD(params,
                                    opt.learning_rate,
                                    momentum=opt.momentum,
                                    weight_decay=opt.weight_decay,
                                    nesterov=opt.nesterov)
    elif opt.optimizer == 'adadelta':
        optimizer = torch.optim.Adadelta(params,
                                         opt.learning_rate,
                                         opt.adadelta_rho,
                                         opt.adadelta_eps,
                                         weight_decay=opt.weight_decay)
    elif opt.optimizer == 'adam':
        optimizer = torch.optim.Adam(params, opt.learning_rate, weight_decay=opt.weight_decay)

    elif opt.optimizer == 'rmsprop':
        optimizer = torch.optim.RMSprop(params, opt.learning_rate, alpha=0.9, momentum=opt.momentum, weight_decay=opt.weight_decay)

    else:
        raise ValueError('Unknown optimizer: ' + opt.optimizer)

    return optimizer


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



def train_one_epoch(train_loader, model, criterion, optimizer, epoch, opt,w_scheduler=None):
    model.train()
    count = len(train_loader.dataset)
    corrects = torch.zeros(3)
    corrects = corrects.to(opt.device)
    
    total_loss = 0
    info = {}
    start_time = time.time()
    for batch, (x, y) in enumerate(train_loader):
        x = x.to(opt.device)
        y = y.to(opt.device)

        transformed_y = y
        # mixup
        if opt.mixup and not opt.label_smoothing:
            transformed_y = one_hot(y, num_classes=opt.num_classes)
            x, transformed_y = mixup(x, transformed_y)
        # label smoothing
        elif not opt.mixup and opt.label_smoothing:
            transformed_y = one_hot(y, num_classes=opt.num_classes, smoothing_eps=0.1)
        # mixup and label smoothing
        elif opt.mixup and opt.label_smoothing:
            transformed_y = one_hot(y, num_classes=opt.num_classes,smoothing_eps=0.1)
            x, transformed_y = mixup(x, transformed_y)
        optimizer.zero_grad()

        with autocast():
            pred = model(x)
            # loss
            loss = criterion(pred,transformed_y)
        total_loss += loss.item()
        # 计算top 1 3 5
        topks_epoch = accuracy(pred,y,topk=(1,3,5))
        n_ = pred.shape[0]
        corrects[0] += topks_epoch[0]*n_
        corrects[1] += topks_epoch[1]*n_
        corrects[2] += topks_epoch[2]*n_

        # 更新权重
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # loss.backward()
        # optimizer.step()

        if w_scheduler!=None and  epoch <= opt.warmup:
            w_scheduler.step()
        # 测试用 正常使用注释掉
        # if batch >200:
        #     break

        if(batch % opt.print_freq ==0):
            logging.info("|{}|-batch:{} top-1: {:3g}, top-3: {:3g}, top-5: {:3g}, loss: {} LR:{:.6g}".format(
                epoch,batch+1,topks_epoch[0],topks_epoch[1],topks_epoch[2],loss.item(), optimizer.param_groups[0]['lr']))


    
    info = myManager(   top1=corrects[0]/count,
                        top3=corrects[1]/count,
                        top5=corrects[2]/count,
                        loss=total_loss/len(train_loader),
                        time=time.time()-start_time)
    return info

def validate(val_loader, model, criterion, opt, epoch='N/A'):
   

    # switch to evaluate mode
    model.eval()
    count = len(val_loader.dataset)
    corrects = [0,0,0]
    total_loss = 0
    info = {}
    start_time = time.time()
    model.eval()
    with torch.no_grad():
        for batch, (x, y) in enumerate(val_loader):
            x = x.to(opt.device)
            y = y.to(opt.device)
            transformed_y = y
            if (opt.mixup or opt.label_smoothing):
                transformed_y = one_hot(y, num_classes=opt.num_classes, smoothing_eps=None)
            pred = model(x)
            # loss
            loss = criterion(pred,transformed_y)
            total_loss += loss.item()
            # 计算top 1 3 5
            topks_epoch = accuracy(pred,y,topk=(1,3,5))
            n_ = pred.shape[0]
            corrects[0] += topks_epoch[0]*n_
            corrects[1] += topks_epoch[1]*n_
            corrects[2] += topks_epoch[2]*n_

            # 测试用 正常使用注释掉
            # if batch >200:
            #     break

            # if(batch % opt.print_freq ==0):
            #     logging.info("Validate epoch:{}, batch:{} top1:{:4g}, top3:{:4g}, top5:{:4g}, loss:{}".format(
            #         epoch,batch+1,topks_epoch[0],topks_epoch[1],topks_epoch[2],loss.item()))


    
    info = myManager(   top1=corrects[0]/count,
                        top3=corrects[1]/count,
                        top5=corrects[2]/count,
                        loss=total_loss/len(val_loader),
                        time=time.time()-start_time)
    return info

def train_all_epochs(opt, model,save_desc ,optimizer, train_loader, criterion, val_loader,scheduler=None,w_scheduler=None,writer=None,saveModel=True):
    timer_start = time.time()
    
    # data_set = DataLoader.get_data(opt)
    # train_loader = data_set['train_loader']
    # val_loader = data_set['val_loader']



    model = model.to(opt.device)
    best_acc = 0
    for epoch in range(1,opt.epochs+1): 
        start = time.time()
        train_info = train_one_epoch(train_loader, model, criterion, optimizer, epoch, opt,w_scheduler)
        finish = time.time()
        logging.info("epoch:{}, top-1:{:3g}, top-3:{:3g}, top-5:{:3g}, loss: {} Time Coumsume:{}s".format(
                epoch,train_info.top1,train_info.top3,train_info.top5,train_info.loss,finish-start))
        
       
        val_info = validate(val_loader, model, criterion, opt)
       
        # 保存最好的模型
        if(val_info.top1 > best_acc):
            best_acc = val_info.top1
            import copy
            if saveModel:
                my_checkpoint(opt,copy.deepcopy(model),val_info,save_desc)

        logging.info('-'*50)
        logging.info("{:4g}\t{:4g}\t{:4g}\t{}".format(
                    val_info.top1,val_info.top3,val_info.top5,val_info.loss))
        logging.info('-'*50)
        # tensorboard
        if writer:
            writer.add_scalar("Train/loss",train_info.loss,epoch)
            writer.add_scalar("Train/Acc",train_info.top1,epoch)
            writer.add_scalar("Test/loss",val_info.loss,epoch)
            writer.add_scalar("Test/Acc",val_info.top1,epoch)

        if scheduler and epoch > opt.warmup:
            scheduler.step()


    logging.info("Training Complete !")
    logging.info("-"*100)
    return best_acc

def print_model(logging,model):
    logging.info('channels:\t{}'.format(model.out_channels))
    logging.info('model matrixs:')
    for matrix in model.matrixs:
        logging.info(str(matrix))
    logging.info('model rates:')
    logging.info(str(model.rates))
    logging.info('down sample {}'.format(model.down_sample))
    logging.info('loading model:')
    logging.info(str(model))


def m_train_process(opt:myOption, Model,save_desc,describe="training",saveModel=True):
    assert opt.save_dir is not None
    setup_seed(opt.magic_number)
    

    # logging
    logging.basicConfig(filename=os.path.join(opt.save_dir,"logs","{}.log".format(describe)),level=logging.INFO,filemode='w')
    logging.info('opt=\n' + str(opt))
    logging.info('-'*50)

    # load dataset
    data_loader_info = DataLoader.get_data(opt)
    train_loader = data_loader_info['train_loader']
    val_loader = data_loader_info['val_loader']

  
    model = Model.to(opt.device)
    # init_params(model)
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.momentum = 0.01
    
    print_model(logging,Model)
    
    if opt.mixup or opt.label_smoothing:
        criterion = cross_entropy
    else:
        criterion = nn.CrossEntropyLoss()
        

    # get optimizer
    optimizer = get_optimizer(model, opt)
    # get scheduler
    if opt.lr_mode == "linear":
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=opt.lr_stage_list, gamma=0.2) #learning rate decay
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.epochs,eta_min=0.0)
    if opt.warmup > 0:
        warmup_scheduler = WarmUpLR(optimizer, len(train_loader) * opt.warmup)
    else:
        warmup_scheduler = None
    logging.info('optimizer is :')
    logging.info(str(optimizer)) 

    # Tensorboard
    writer = SummaryWriter(log_dir=os.path.join(
            "runs", "CModel", time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())))
    input_tensor = torch.Tensor(1, 3, 32, 32)   
    input_tensor = input_tensor.to(opt.device)

    writer.add_graph(model, input_tensor)
    writer.add_text(tag="CModel",text_string='channels:{}\tsize:{}MB'.format(model.out_channels,sum([param.nelement() for param in model.parameters()])/(1024**2)))
    best_acc = train_all_epochs(opt, model,save_desc, optimizer, train_loader, criterion, val_loader,scheduler=scheduler,w_scheduler=warmup_scheduler,writer=writer,saveModel=saveModel)
    writer.close()
    return best_acc

    



if __name__ == "__main__":
    opt = myOption(data_dir="data",dataset='CIFAR10',num_workers=0,
            epochs=600,
            num_classes =100,
            optimizer = 'sgd',
            batch_size = 64,
            augmentation = False,
            learning_rate=0.1,
            momentum = 0.9,
            weight_decay = 5e-4,
            save_dir="./records",
            pop_size = 50,
            max_gen =40,
            cell_size = 5,
            max_length = 4,
            caiculate_time = 0,
            mixup = False,
            label_smoothing = True,
            lr_stage_list = [60,120,160],
            warmup = 5,
            random_erase = True,
            cutout = False,
            lr_mode = "cosine",
            device = "cuda:0",
            magic_number = 38
            )
    setup_seed(opt.magic_number)
    pop = np.load("./records/populations/3x5-pops:50-gen:40-zen-seed:36-is_diffuse-True.npy",allow_pickle=True)[-1]
    from Model.Construct_nasbench_style import CModel
    
    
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
    print()

    index = sorted(index)
    # model = resnet50(num_classes=100)
    # total = sum([param.nelement() for param in model.parameters()])
    # print(total/(1000**2))
    # mymain(opt,model)
    best_acc = []
    SCALE_DEEP = 3
    for scale_deep in range(0,SCALE_DEEP):
        count = 1
        for i in index:
            m = ms[i].tolist()
            r = rs[i].tolist()
            c = copy.deepcopy(cs[i]).tolist()
            for s in range(scale_deep):
                m.append(m[-1])
                r.append(r[-1])
                c.append(c[-1]) 
            m,r,c = np.asarray(m),np.asarray(r),np.asarray(c)
            old = copy.deepcopy(c)
        
            
            # c[-1] = c[-1]*1.5
            # print(r)
            model = CModel(matrixs=m,rates=r,out_channels=c,opt=opt,down_sample=2)
            model.train()
            total = sum([param.nelement() for param in model.parameters()])
            print(model.get_parameters()/(1024**2),total/(1024**2),old,c)
            acc = mymain(opt,model)
            with open("./records/logs/record_acc_deep.txt".format(count),"a+") as f:
                mes_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
                messgae = mes_time+"\t"+"Param:{}M\tBest Acc:{}\tScale:{}\tIndex:{}".format(model.get_parameters()/(1024**2),acc,scale_deep+1,count)
                f.write(messgae+'\n')
            count += 1
            if count>=5:
                break
        
