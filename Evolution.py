import torch
import torch.nn.functional as F
import numpy as np
import copy
import matplotlib.pyplot as plt
from Model.Construct_nasbench_style import CModel
from utils.global_utils import myOption
from utils.compute_te_nas_score import compute_NTK_score
from utils.compute_zen_score import compute_nas_score
from utils.graph_utils import is_full_dag
# from train_process import mymain
from utils.tsne import plot_embedding_2d

class P():
    def __init__(self,matrix,rate,out_channel,fitness) -> None:
        self.matrix = matrix
        self.rate = rate
        self.out_channel = out_channel
        self.fitness = fitness
    


class Population():
    def __init__(self,opt:myOption):
        self.opt = opt
        # 当前种群
        self.matrix_pop = []
        self.rate_pop = []
        self.out_channel_pop = []
        # 变异维度概率
        self.prob_type = [0.7,0.1,0.2]


        # 待定下一代种群
        self.next_matrix_pop = []
        self.next_rate_pop = []
        self.next_out_channel_pop = []
        self.fitness = []
        self.next_fitness = []
        self.records = []

    def init_population(self):
        self.matrix_pop = []
        self.rate_pop = []
        self.out_channel_pop = []
        for i in range(self.opt.pop_size):
            self.matrix_pop.append(self.get_matrixs(opt.max_length))
            self.rate_pop.append(self.get_rates(opt.max_length))
            self.out_channel_pop.append(self.get_channels())
            
        print("--init population is complete--")
        
        # return np.asarray(matrixs), np.asarray(rates) 
    

    # 完全随机有向无环图
    def get_matrixs(self,count):
        seqs = []
        while(len(seqs)<count):
           
            length = self.opt.cell_size
            matrix = np.zeros((self.opt.cell_size,self.opt.cell_size))
            
            bits = np.random.randint(0,2,int(length*(length-1)/2))
            k = 0
            for i in range(0,length):
                for j in range(i+1,length):
                    matrix[i][j] = bits[k]
                    k+=1
            # 除开第0列 不能有其他列全0
            matrix[0,1] = 1
            # 合理的有向无环图，无悬挂节点，且边的数量小于结点的1.5倍
            if(is_full_dag(matrix) and np.sum(matrix)<=(int(opt.cell_size*1.5))):
                seqs.append(matrix)
    
        if count == 1:
            return seqs[0]
        return seqs


    # 随机构建分配矩阵，控制FlexConv不同卷积感受野的大小比例
    def get_rates(self,count):
        seqs = []
        while(len(seqs)<count):
            A = np.zeros(shape=(self.opt.cell_size,3))
            for k in range(opt.cell_size):
                list1 = []
                list1 = np.random.randint(0,16,2).tolist()
                # for i in range(0,2):
                #     a = random.randint(0,16)    # 生成 n-1 个随机节点
                #     list1.append(a)
                list1.sort()                        # 节点排序
                list1.append(16)                # 设置第 n 个节点为amount，即总金额

                list2 = []
                for i in range(len(list1)):
                    if i == 0:
                        b = list1[i]                # 第一段长度为第 1 个节点 - 0
                    else:
                        b = list1[i] - list1[i-1]   # 其余段为第 n 个节点 - 第 n-1 个节点
                    list2.append(b)
                A[k] = np.asarray(list2)
            # print(A)
            B = np.asarray([A[i]/np.sum(A[i]) for i in range(A.shape[0])]) 
            seqs.append(B)
        if count ==1:
            return seqs[0]
        return seqs
    
    # 随机构造Channel list
    def get_channels(self):
        index = [i for i in range(len(self.opt.channels_seeds))]
        index = np.random.choice(index,size=self.opt.max_length,replace=True)
        ret_channel = [opt.channels_seeds[i] for i in index]
        # ret_channel = [64,64,128,128]
        return ret_channel

    # 获取种群所有个体的适应度
    def get_fitness(self):
        self.fitness = []
        for m,r,c in zip(self.matrix_pop,self.rate_pop,self.out_channel_pop):
            network = CModel(matrixs=np.asarray(m),rates=r,out_channels=c,opt=opt,down_sample=2).to(opt.device)
            if self.opt.proxy == 'zen':
                score = compute_nas_score(gpu='0',model=network,resolution=self.opt.input_image_size,batch_size=64,repeat=10,mixup_gamma=1e-2)['avg_nas_score']
            else:
                score = compute_NTK_score(gpu=opt.device, model=network, resolution=32, batch_size=64,repeat_count=10)
            self.fitness.append(score)
        # for c,f in zip(self.out_channel_pop,self.fitness):
        #     print(c,'\t',f)

    # 通过结构编码获取单个个体的适应度
    def get_fitness_idi(self,m,r,c):
        network = CModel(matrixs=m,rates=r,out_channels=c,opt=opt,down_sample=2).to(opt.device)
        if self.opt.proxy == 'zen':
        
            score = compute_nas_score(gpu='0',model=network,resolution=self.opt.input_image_size,batch_size=64,repeat=10,mixup_gamma=1e-2)['avg_nas_score']
        else:
            score = compute_NTK_score(gpu=opt.device, model=network, resolution=32, batch_size=64,repeat_count=10)
        return score

    # 变异操作
    def mutation(self,m,r,c):
        m = copy.deepcopy(m)
        r = copy.deepcopy(r)
        c = copy.deepcopy(c)

        chose = np.random.choice([1,2,3],size=1,p=self.prob_type)

        if chose == 1:
            # matrix mutation
            pos_ = np.random.randint(0,m.shape[0])
            m[pos_] = self.get_matrixs(1)

        if chose == 2:
            # rates mutation
            pos_ = np.random.randint(0,r.shape[0])
            r[pos_] = self.get_rates(1)
        if chose == 3:
            # channel mutation
            pos_ = np.random.randint(0,len(c))
            c[pos_] = np.random.choice(self.opt.channels_seeds,size=1)
            pass

        return m,r,c
    
    # 交叉操作
    def crossover(self,m1,r1,c1,m2,r2,c2):
        m1 = copy.deepcopy(m1)
        r1 = copy.deepcopy(r1)
        c1 = copy.deepcopy(c1)

        m2 = copy.deepcopy(m2)
        r2 = copy.deepcopy(r2)
        c2 = copy.deepcopy(c2)

        chose = np.random.choice([1,2,3],size=1,p=self.prob_type)

        if chose == 1:
            # matrix crossover
            pos_ = np.random.randint(0,m1.shape[0])
            t = m1[pos_]
            m1[pos_] = m2[pos_]
            m2[pos_] = t

        if chose == 2:
            # rates crossover
            pos_ = np.random.randint(0,r1.shape[0])
            t = r1[pos_]
            r1[pos_] = r2[pos_]
            r2[pos_] = t

        if chose == 3:
            # channel crossover
            pos_ = np.random.randint(0,len(c1))
            t = c1[pos_]
            c1[pos_] = c2[pos_]
            c2[pos_] = t

        return m1,r1,c1,m2,r2,c2

    # diffuse 操作
    def diffuse(self):
        import itertools
        temps = []
        pre_size = len(self.fitness)
        # 将网络编码张开为一维向量
        for m,r,c in zip(self.matrix_pop,self.rate_pop,self.out_channel_pop):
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
        print(temps.shape)
        # 去除重复的结构，对去重后的种群缺失的个体进行 精英构造
        ret,index =np.unique(temps,return_index=True,axis=0)
        # print(index)

        self.matrix_pop = copy.deepcopy(np.asarray(self.matrix_pop)[index].tolist())
        self.rate_pop = copy.deepcopy(np.asarray(self.rate_pop)[index].tolist())
        self.out_channel_pop = copy.deepcopy(np.asarray(self.out_channel_pop)[index].tolist())
        self.fitness = copy.deepcopy(np.asarray(self.fitness)[index].tolist())

        # 空缺的个体由diffuse操作填充
        remain_size = pre_size - len(self.fitness)
        print("remain-size:\t",remain_size)
        if remain_size > 0:
            for i in range(remain_size):
                alpha = np.random.randint(0,len(self.fitness))
                # print(alpha)
                # 随机选取一个个体
                m = np.asarray(copy.deepcopy(self.matrix_pop[alpha])) 
                r = np.asarray(copy.deepcopy(self.rate_pop[alpha]))
                c = np.asarray(copy.deepcopy(self.out_channel_pop[alpha]))
                # print(r.shape)
            
                beta = np.random.randint(0,r.shape[1])
                for j in range(r.shape[0]):
                    new_rate = []
                    for k in range(3):
                        new_rate.append(r[j][beta][(k+1)%3])
                    r[j][beta] = new_rate

                self.matrix_pop.append(m)
                self.rate_pop.append(r)
                self.out_channel_pop.append(c)
                self.fitness.append(self.get_fitness_idi(m,r,c))       
    
       

    def my_record(self,gen):
        heat_map = np.zeros(self.opt.cell_size,self.opt.cell_size)
        records_matrix = []
        for idvi in self.matrix_pop:
            for mat in idvi:
                heat_map = np.add(heat_map,mat)
        records_matrix.append(heat_map)


    def evolve(self,elite=3):
        self.init_population()
        
        plt.figure(figsize=(10,10))
        # 阶段一 对于结构和宽度的演化
        for gen in range(1,opt.max_gen+1):
            print(gen)
            self.get_fitness()
            print(len(self.matrix_pop))

            # 记录每一代的种群
            self.records.append(P(copy.deepcopy(self.matrix_pop),copy.deepcopy(self.rate_pop),copy.deepcopy(self.out_channel_pop),copy.deepcopy(self.fitness)))
            index = np.argsort(self.fitness)
            index = index[::-1]
              
            # 添加精英
            self.next_matrix_pop.extend(copy.deepcopy(np.asarray(self.matrix_pop)[index[:elite]].tolist()))
            self.next_rate_pop.extend(copy.deepcopy(np.asarray(self.rate_pop)[index[:elite]].tolist()))
            self.next_out_channel_pop.extend(copy.deepcopy(np.asarray(self.out_channel_pop)[index[:elite]].tolist()))
            self.next_fitness.extend(copy.deepcopy(np.asarray(self.fitness)[index[:elite]].tolist()))

            print("elite-group")
            print(np.asarray(self.fitness)[index[:elite]])

            # 转换为list
            # self.matrix_pop = self.matrix_pop.tolist()
            # self.rate_pop = self.rate_pop.tolist()
            # self.out_channel_pop = self.out_channels.tolist()
            # self.fitness = self.fitness.tolist()

            # 变异 交叉操作
            for index, (m,r,c) in enumerate(zip(copy.deepcopy(self.matrix_pop),copy.deepcopy(self.rate_pop),copy.deepcopy(self.out_channel_pop))):
                m = np.asarray(m)
                r = np.asarray(r)
                c = np.asarray(c)
                # print(index)
                m_r = np.random.random()
                c_r = np.random.random()
                if(m_r <= opt.mutation_rate):

                    m,r,c = self.mutation(m,r,c)
                
                    self.matrix_pop.append(m)
                    self.rate_pop.append(r)
                    self.out_channel_pop.append(c)
                    self.fitness.append(self.get_fitness_idi(m,r,c))

                    # # 操作变异
                    # new_rate = mutation_rate(rate,next_rates[np.random.randint(0,len(next_rates)-1)])
                    # matrixs.append(copy.deepcopy(matrix))
                    # rates.append(new_rate)
                    # fitness.append(get_fitness([matrix], [new_rate], opt)[0])

                    # # 旋转变异
                    # new_matrix = mutation_rotate(matrix)
                    # matrixs.append(new_matrix)
                    # rates.append(copy.deepcopy(rate))
                    # # print(new_matrix.shape,rate.shape)
                    # fitness.append(get_fitness([new_matrix], [rate], opt)[0])

                if(c_r <= opt.crossover_rate):
                
                    pos = np.random.randint(0,len(self.matrix_pop))
                    m1,r1,c1,m2,r2,c2 = self.crossover(m,r,c,self.matrix_pop[pos],self.rate_pop[pos],self.out_channel_pop[pos])

                    # 更新A
                    self.matrix_pop.append(m1)
                    self.rate_pop.append(r1)
                    self.out_channel_pop.append(c1)
                    self.fitness.append(self.get_fitness_idi(m1,r1,c1))

                    # 更新B
                    self.matrix_pop.append(m2)
                    self.rate_pop.append(r2)
                    self.out_channel_pop.append(c2)
                    self.fitness.append(self.get_fitness_idi(m1,r1,c2))

            # 过滤操作
            if opt.is_diffuse:
                self.diffuse()


            # 选择操作
            remain_size = opt.pop_size - elite
            # print("remain_size",remain_size)
            # p = (1/fitness)/(np.sum(1/fitness))
            p = self.fitness/np.sum(self.fitness)
            # 轮盘赌选择
            index = np.random.choice(range(len(self.matrix_pop)), size=remain_size, replace=False, p=p)
            # print(index)
            
            self.next_matrix_pop.extend(np.asarray(self.matrix_pop)[index].tolist())
            self.next_rate_pop.extend(np.asarray(self.rate_pop)[index].tolist())
            self.next_out_channel_pop.extend(np.asarray(self.out_channel_pop)[index].tolist())
            self.next_fitness.extend(np.asarray(self.fitness)[index].tolist())

            # print(len(self.next_matrix_pop))

            self.matrix_pop = self.next_matrix_pop
            self.rate_pop = self.next_rate_pop
            self.out_channel_pop = self.next_out_channel_pop
            self.fitness = self.next_fitness

            self.next_matrix_pop = []
            self.next_rate_pop = []
            self.next_out_channel_pop = []
            self.next_fitness = []

            


            # 更新选择交叉变异种类的概率
            if(gen>=20):
                self.prob_type = [0.1,0.7,0.2]


        self.get_fitness()
        index = np.argsort(self.fitness)
        index = index[::-1]
        # print(np.asarray(self.fitness)[index])
        # print(len(self.matrix_pop))
        # plot_embedding_2d(self.records) 
        # plt.savefig("/home/meihongtao/data/NAS-DEMO/records/images/{}x{}-pops:{}-gen:{}-ntk-seed:{}.png".format(opt.max_length,opt.cell_size,opt.pop_size,opt.max_gen,opt.magic_number),dpi=500)
        np.save("./records/populations/{}x{}-pops:{}-gen:{}-{}-seed:{}-is_diffuse-{}".format(self.opt.max_length,self.opt.cell_size,self.opt.pop_size,self.opt.max_gen,self.opt.proxy,self.opt.magic_number,self.opt.is_diffuse),self.records)
        return 0


if __name__ == '__main__':
    opt = myOption(data_dir="data",dataset='CIFAR10',num_workers=4,
            epochs=200,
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
            max_length = 3,
            caiculate_time = 0,
            mixup = False,
            label_smoothing = False,
            lr_stage_list = [60,120,160],
            warmup = 1,
            # device="cuda:0",
            device="cpu",
            magic_number = 36,
            is_diffuse = False,
            proxy = "zen"
            )
    torch.manual_seed(opt.magic_number)     # 为CPU设置随机种子
    torch.cuda.manual_seed(opt.magic_number)      # 为当前GPU设置随机种子（只用一块GPU）
    np.random.seed(opt.magic_number)
    import time
    tic = time.time()
    proxys = ["zen",]
    bools = [True,False]
    MYJOBS = [[3,5],[4,5],[2,7],[3,7]]
    for o in bools:
        for job in MYJOBS[:]:
            opt.proxy = "zen"
            opt.is_diffuse = o
            opt.max_length = job[0]
            opt.cell_size = job[1]
            Pop = Population(opt)
        # Pop.init_population()
            Pop.evolve()
           

    # for m_,r_,c_,f_ in zip(m,r,c,fits):
    #     model = CModel(matrixs=np.asarray(m_),rates=r_,out_channels=c_,opt=opt,down_sample=2).to(opt.device)
    #     acc = mymain(opt,model,describe="training_zen_{:.2g}".format(f_))
    #     param = sum([param.nelement() for param in model.parameters()])/(1000**2)
    #     params.append(param)
    #     accs.append(acc)
    # # print((toc-tic)/(24*60*60))
    # save_dict = {
    #     "acc":accs,
    #     "fits":list(fits),
    #     "params":params,
    # }
    # np.save("/home/coder/project/NAS-DEMO/records/acc_fit_param.npy", save_dict)
    # model = CModel(matrixs=np.asarray(m[0]),rates=r[0],out_channels=c[0],opt=opt,down_sample=2).to(opt.device)
    # total = sum([param.nelement() for param in model.parameters()])
    # print(total/(1000**2))
    # mymain(opt,model,describe="training")