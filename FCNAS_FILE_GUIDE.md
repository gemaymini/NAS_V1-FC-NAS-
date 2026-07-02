# FC-NAS 代码仓库文件说明

本文档根据当前仓库源码、脚本、实验文件和资源文件整理，用于说明 FC-NAS 代码中各文件的用途。

说明：

- `.git/` 是 Git 版本库元数据，`.venv/` 是本地 Python 虚拟环境，通常不属于论文代码本体，本文不逐一展开。
- `__pycache__/` 目录下的 `.pyc` 文件是 Python 运行后生成的字节码缓存，不是手写源码。本文会列出它们对应的源码来源和用途。
- 根目录 PDF 是论文/答辩稿资料，代码主要围绕轻量化卷积神经网络结构搜索、遗传算法/NSGA-II、零成本代理指标和候选网络训练验证展开。

## 一、整体结构

| 路径 | 作用 |
| --- | --- |
| `Blocks/` | 基础网络算子和模块定义，如卷积块、池化块、DenseNet/ResNet 风格模块。 |
| `DataLoader/` | 数据集加载、CIFAR/ImageNet 等数据增强策略、AutoAugment。 |
| `Draws/` | 绘图脚本。 |
| `Model/` | 搜索空间中的模型构造、NASBench 风格 Cell、模型评估和早期训练测试代码。 |
| `extra_exp/` | 论文相关补充实验，包括 CIFAR 对比、零成本指标相关性、宽深影响实验和引言图绘制。 |
| `patent_exp/` | 专利/展示实验相关脚本、图片、日志和 ResNet 对比模型。 |
| `utils/` | 通用工具函数、图结构判断、随机种子、零成本指标、NTK、可视化工具。 |
| `ablation_exp/` | 消融实验目录；当前目录为空。 |

## 二、核心运行流程

该工程的主要流程可以概括为：

1. 用矩阵、操作比例 `rate`、通道数 `channels` 表示一个候选 CNN 结构。
2. `Model/Construct_nasbench_style.py` 根据这些编码构造 `CModel`。
3. `Evolution.py`、`NSGAII.py`、`play_ground.py` 等脚本执行遗传搜索、多目标搜索或测试性搜索。
4. 搜索过程中可用 `utils/compute_zen_score.py`、`utils/compute_te_nas_score.py`、`utils/compute_syncflow_score.py` 等零成本指标快速评价候选结构。
5. 得到候选结构后，通过 `train_process.py` 或 ImageNet 训练脚本进行完整训练和验证。

## 三、根目录文件

| 文件 | 作用 |
| --- | --- |
| `6223112022-梅洪滔-基于遗传算法的轻量化卷积神经网络结构搜索-人工智能-方伟-05-29-答辩修订版.pdf` | 与本代码对应的论文/答辩稿资料。代码中的 FC-NAS 搜索、结构缩放、训练和实验脚本服务于该论文工作。 |
| `__init__.py` | 将根目录加入 `sys.path`，便于跨目录导入模块。 |
| `dockerfile` | 基于 `nvidia/cuda:11.8.0-base-ubuntu22.04` 的简单 CUDA 环境镜像定义，并替换 Ubuntu 软件源为阿里云镜像。 |
| `netlogin.sh` | 江南大学校园网登录脚本，通过 `curl` 请求门户登录接口。 |
| `setting.py` | 早期/简化配置类，包含结构长度、迭代代数、种群数量、卷积核大小等参数。 |
| `scale_func.py` | 定义 `myScaler`，对结构编码做深度扩展和宽度扩展，即复制最后一层并按比例放大通道数。 |
| `Evolution.py` | 主要遗传算法搜索脚本。定义个体 `P` 和种群 `Population`，包含初始化、适应度计算、变异、交叉、扩散、记录和演化流程；适应度可结合 NTK、Zen 等代理指标。 |
| `NSGAII.py` | NSGA-II 多目标进化搜索实现。定义个体 `Idivi`，支持多目标适应度、支配关系判断、非支配排序、拥挤/比较、变异和交叉。 |
| `play_ground.py` | 实验性搜索脚本，用于快速构造个体、计算适应度、变异/交叉和运行简化演化流程。 |
| `script.py` | CIFAR 等任务上的批量训练/验证脚本。设置候选结构矩阵、操作比例、通道数，调用 `m_train_process` 训练模型。 |
| `new_world.py` | 对指定搜索得到的结构做宽深缩放实验，枚举深度和宽度缩放组合并训练评估。 |
| `new_world_copy.py` | `new_world.py` 的副本/变体，功能基本一致，用于另一组同类缩放实验。 |
| `test.py` | 根目录模型验证脚本。构造 `CModel`，加载测试集和模型权重，计算 top-1/top-5 准确率。 |
| `train_process.py` | 通用训练主流程。包含学习率 warmup、准确率计算、mixup、label smoothing、优化器构造、训练/验证循环、checkpoint 保存和 `m_train_process` 入口。 |
| `train_imagenet_offcial.py` | 基于 torchvision 官方 ImageNet 示例改造的训练脚本，支持分布式/多进程、checkpoint、训练和验证；额外提供 `main_cmodel` 用于训练搜索得到的 `CModel`。 |
| `train_process_deep.py` | 对候选结构做“加深”版本的训练实验脚本。 |
| `train_process_width.py` | 对候选结构做“加宽”版本的训练实验脚本。 |
| `train_process_width_deep.py` | 同时进行宽度和深度变化的训练实验脚本。 |
| `train_process_imagenet.py` | ImageNet 场景下的结构缩放训练脚本，使用 `myScaler` 调整结构。 |
| `train_process_imagenet_copy.py` | ImageNet 训练脚本副本/变体，调用 `train_imagenet_offcial.main_cmodel` 训练候选模型。 |
| `valid_zen_score.py` | 验证 Zen-score 与候选结构训练效果关系的实验脚本。 |

## 四、`Blocks/`

| 文件 | 作用 |
| --- | --- |
| `Blocks/__init__.py` | 将 `Blocks` 目录加入 `sys.path`，便于导入模块。 |
| `Blocks/blocks.py` | 定义可复用网络块：`ConvBlock`、`PoolBlock`、`DensenetBlock`、`InputBlock`、`OutputBlock`、`TransitionBlock`、`ResidualBlock`。这些是搜索空间或早期模型构造的基础模块。 |
| `Blocks/operator.py` | 定义更简单的算子封装：`conv_operator` 和 `transition_operator`，用于卷积与通道/尺寸转换。 |

## 五、`DataLoader/`

| 文件 | 作用 |
| --- | --- |
| `DataLoader/__init__.py` | 数据加载主模块。定义 `Cutout`、`RandomErasing`、`Lighting` 等增强类，并通过 `get_data` 根据配置返回训练/验证数据加载器；支持 CIFAR、ImageNet 等数据处理路径。 |
| `DataLoader/autoaugment.py` | AutoAugment 实现，包含 ImageNet、CIFAR10、SVHN 策略和多种图像变换子策略，如 shear、translate、rotate、color、posterize、solarize 等。 |

## 六、`Model/`

| 文件 | 作用 |
| --- | --- |
| `Model/__init__.py` | 将 `Model` 目录加入 `sys.path`，便于模块导入。 |
| `Model/Blocks.py` | 与 `Blocks/blocks.py` 内容基本一致，是模型块定义的旧位置或复制版本。 |
| `Model/Construct_nasbench_style.py` | 代码核心之一。按 NASBench 风格构造搜索网络，定义 `ECABlock`、`FlexibleConV`、`DepthwiseSeparableConv`、`unit`、`Cell`、`OutCell`、`CModel`，支持根据邻接矩阵、操作比例和通道数构建网络，并估算参数量/FLOPs。 |
| `Model/Construct_3dim_style.py` | 另一套三维/序列风格的模型构造方式。定义 `Model`、`SuperModel`，以及 `GenerateSeq`、`ConstructModelbySeq`、`ConstructNet`、`get_one_model` 等函数。 |
| `Model/Evaluation.py` | 早期模型评估工具，包含 MNIST/FashionMNIST 风格的数据加载、训练、测试和 `GetScore` 参数/FLOPs 统计。 |
| `Model/train.py` | 早期训练/测试函数模板，提供通用 `train` 和 `test` 循环。 |
| `Model/test.py` | 早期网络结构测试文件，定义示例 `NeuralNetwork`，组合 `Blocks` 中的模块进行训练/测试实验。 |

## 七、`utils/`

| 文件 | 作用 |
| --- | --- |
| `utils/__init__.py` | 将 `utils` 目录加入 `sys.path`。 |
| `utils/global_utils.py` | 全局配置与工具。定义 `myOption`，集中保存训练、数据、优化器、增强、搜索策略、个体编码等参数；定义个体记录类 `P`、目录创建和日志初始化函数。 |
| `utils/graph_utils.py` | 图结构工具。用于判断有向无环图是否连通/完整、计算边数、对模块图做哈希、图置换和同构判断。 |
| `utils/ntk.py` | NTK 相关工具。包含模型初始化、BN 重估和 NTK Gram 矩阵计算函数。 |
| `utils/compute_te_nas_score.py` | TE-NAS/NTK 相关零成本评价指标。包含线性区域计数类、hook 采样、RN score、BN 重估、NTK score 计算等。 |
| `utils/compute_zen_score.py` | Zen-NAS 风格的零成本指标。通过随机输入扰动和网络响应计算候选结构的 Zen score。 |
| `utils/compute_syncflow_score.py` | SynFlow 零成本指标实现。包含权重初始化、层指标抽取、每权重 SynFlow 计算和总分计算。 |
| `utils/seed_config.py` | 固定 `torch`、`numpy`、`random` 随机种子，提升实验可复现性。 |
| `utils/tools.py` | 通用实验工具。包含直方图/统计绘图、结构差异计算 `calculate_differ`、个体写文件等函数。 |
| `utils/myplot.py` | 论文/实验可视化工具。支持散点图、箱线图、GIF、种群多样性、适应度、权重变化和 3D 散点图。 |
| `utils/tsne.py` | 使用 sklearn TSNE 将高维编码/特征降到二维并绘制散点图。 |
| `utils/VisualMartix.py` | 绘制矩阵热力图/结构邻接矩阵的工具。 |
| `utils/conpute_mean_std.py` | 数据集均值和标准差计算脚本。文件名中 `conpute` 应为 `compute` 的拼写错误；定义自定义图片数据集 `MyDataset` 和图片统计函数。 |

## 八、`Draws/`

| 文件 | 作用 |
| --- | --- |
| `Draws/plot_scatter_fit_acc.py` | 绘制适应度与准确率之间散点/拟合关系的工具函数，用于分析代理指标和真实性能的相关性。 |

## 九、`extra_exp/`

### `extra_exp/compare_cifar/`

| 文件 | 作用 |
| --- | --- |
| `extra_exp/compare_cifar/scale_large.py` | CIFAR 对比实验中的大尺度宽深缩放脚本，枚举缩放组合后调用训练流程。 |
| `extra_exp/compare_cifar/CIFAR10-W-D.txt` | CIFAR10 宽深缩放实验结果记录文本。 |
| `extra_exp/compare_cifar/records/logs/5E-4-CIFAR100-W-D.log` | CIFAR100 宽深实验日志，学习率/权重衰减等配置体现在文件名中。 |
| `extra_exp/compare_cifar/records/saved/` | 实验 checkpoint/保存结果目录；当前没有文件。 |

### `extra_exp/freetrain_metrices/`

| 文件 | 作用 |
| --- | --- |
| `extra_exp/freetrain_metrices/get_ntkscore.py` | 批量计算候选结构 NTK、SynFlow、NASWOT/零成本代理分数的脚本。注意源码中导入了 `utils.compute_NASWOT_score`，当前仓库未看到对应 `.py` 文件，运行时可能需要补齐。 |
| `extra_exp/freetrain_metrices/get_time.py` | 统计不同零成本指标计算耗时的脚本。 |
| `extra_exp/freetrain_metrices/kendall.py` | 读取准确率与 Zen score 文本，计算 Kendall 秩相关系数，用于验证代理指标和真实性能的相关性。 |
| `extra_exp/freetrain_metrices/acc.txt` | 候选结构真实性能/准确率记录。 |
| `extra_exp/freetrain_metrices/zen_score.txt` | 候选结构 Zen-score 记录。 |
| `extra_exp/freetrain_metrices/ntk_score.txt` | 候选结构 NTK score 记录。 |
| `extra_exp/freetrain_metrices/naswot.txt` | 候选结构 NASWOT 指标记录。 |

### `extra_exp/introduction_image/`

| 文件 | 作用 |
| --- | --- |
| `extra_exp/introduction_image/plot.py` | 绘制论文引言/方法示意图相关数据图的脚本。 |
| `extra_exp/introduction_image/intro_compare.svg` | 由绘图脚本或外部工具生成的引言对比图 SVG。 |
| `extra_exp/introduction_image/dd.png` | 引言或实验展示使用的 PNG 图片资源。 |

### `extra_exp/we_influence/`

| 文件 | 作用 |
| --- | --- |
| `extra_exp/we_influence/script.py` | 宽度/深度或权重衰减等因素影响实验的训练脚本。 |
| `extra_exp/we_influence/test.py` | 对该实验中训练得到的模型进行测试/验证的脚本。 |
| `extra_exp/we_influence/records/logs/5E-4-CIFAR10-W-D.log` | CIFAR10 宽深影响实验主日志。 |
| `extra_exp/we_influence/records/logs/5E-4-CIFAR10-W-D-2.log` | CIFAR10 宽深影响实验第 2 组日志。 |
| `extra_exp/we_influence/records/logs/5E-4-CIFAR10-W-D-3.log` | CIFAR10 宽深影响实验第 3 组日志。 |
| `extra_exp/we_influence/records/logs/5E-4-CIFAR10-W-D-4.log` | CIFAR10 宽深影响实验第 4 组日志。 |
| `extra_exp/we_influence/records/logs/5E-4-CIFAR10-W-D-5.log` | CIFAR10 宽深影响实验第 5 组日志。 |
| `extra_exp/we_influence/records/logs/5E-4-CIFAR10-W-D-CIFAR100.log` | 在 CIFAR100 设置上复用/迁移 CIFAR10 宽深实验的主日志。 |
| `extra_exp/we_influence/records/logs/5E-4-CIFAR10-W-D-CIFAR100-2.log` | CIFAR100 相关第 2 组日志。 |
| `extra_exp/we_influence/records/logs/5E-4-CIFAR10-W-D-CIFAR100-3.log` | CIFAR100 相关第 3 组日志。 |
| `extra_exp/we_influence/records/logs/5E-4-CIFAR10-W-D-CIFAR100-4.log` | CIFAR100 相关第 4 组日志。 |
| `extra_exp/we_influence/records/logs/5E-4-CIFAR10-W-D-CIFAR100-5.log` | CIFAR100 相关第 5 组日志。 |
| `extra_exp/we_influence/records/saved/` | 实验模型或 checkpoint 保存目录；当前没有文件。 |

## 十、`patent_exp/`

| 文件 | 作用 |
| --- | --- |
| `patent_exp/patent_exp_script.py` | 专利/展示实验的训练脚本，结构和缩放逻辑与主实验脚本相近。 |
| `patent_exp/image_classify.py` | 使用搜索得到的 `CModel` 进行图像分类验证/推理的脚本。 |
| `patent_exp/image_classify_resnet.py` | 使用 ResNet/DenseNet 等 torchvision 模型进行图像分类对比验证的脚本。 |
| `patent_exp/resnet.py` | 训练/测试 ResNet34 等 torchvision 模型的对比脚本。 |
| `patent_exp/fun.py` | 专利展示相关的辅助实验脚本，导入 torchvision 和模型组件，用于快速验证或演示。 |
| `patent_exp/ours.png` | 搜索得到的模型或 FC-NAS 方法效果展示图片。 |
| `patent_exp/resnet.png` | ResNet 对比结果或展示图片。 |
| `patent_exp/resnet.pth` | ResNet 模型权重文件，用于 `image_classify_resnet.py` 或相关验证脚本加载。 |
| `patent_exp/record/logs/5E-4-CIFAR100-W-D.log` | 专利实验中的 CIFAR100 宽深缩放训练日志。 |
| `patent_exp/record/saved/` | 专利实验 checkpoint/保存目录；当前没有文件。 |

## 十一、Python 字节码缓存

这些文件由 Python 解释器自动生成，可以帮助加速导入；删除后运行源码会重新生成。它们不承载新的业务逻辑。

| 文件 | 对应源码/作用 |
| --- | --- |
| `__pycache__/scale_func.cpython-39.pyc` | `scale_func.py` 的 Python 3.9 缓存。 |
| `__pycache__/setting.cpython-38.pyc` | `setting.py` 的 Python 3.8 缓存。 |
| `__pycache__/train_imagenet_offcial.cpython-39.pyc` | `train_imagenet_offcial.py` 的 Python 3.9 缓存。 |
| `__pycache__/train_process.cpython-38.pyc` | `train_process.py` 的 Python 3.8 缓存。 |
| `__pycache__/train_process.cpython-39.pyc` | `train_process.py` 的 Python 3.9 缓存。 |
| `Blocks/__pycache__/__init__.cpython-38.pyc` | `Blocks/__init__.py` 的 Python 3.8 缓存。 |
| `Blocks/__pycache__/__init__.cpython-39.pyc` | `Blocks/__init__.py` 的 Python 3.9 缓存。 |
| `Blocks/__pycache__/Blocks.cpython-36.pyc` | 旧版 `Blocks.py`/同名模块的 Python 3.6 缓存。当前 `Blocks/` 下源码名为 `blocks.py`，该缓存可能来自历史文件名。 |
| `Blocks/__pycache__/Blocks.cpython-38.pyc` | 旧版 `Blocks.py`/同名模块的 Python 3.8 缓存。 |
| `DataLoader/__pycache__/__init__.cpython-38.pyc` | `DataLoader/__init__.py` 的 Python 3.8 缓存。 |
| `DataLoader/__pycache__/__init__.cpython-39.pyc` | `DataLoader/__init__.py` 的 Python 3.9 缓存。 |
| `DataLoader/__pycache__/autoaugment.cpython-38.pyc` | `DataLoader/autoaugment.py` 的 Python 3.8 缓存。 |
| `DataLoader/__pycache__/autoaugment.cpython-39.pyc` | `DataLoader/autoaugment.py` 的 Python 3.9 缓存。 |
| `Model/__pycache__/__init__.cpython-38.pyc` | `Model/__init__.py` 的 Python 3.8 缓存。 |
| `Model/__pycache__/__init__.cpython-39.pyc` | `Model/__init__.py` 的 Python 3.9 缓存。 |
| `Model/__pycache__/Blocks.cpython-38.pyc` | `Model/Blocks.py` 的 Python 3.8 缓存。 |
| `Model/__pycache__/Blocks.cpython-39.pyc` | `Model/Blocks.py` 的 Python 3.9 缓存。 |
| `Model/__pycache__/Construct.cpython-38.pyc` | 历史 `Model/Construct.py` 的缓存；当前仓库未见对应源码。 |
| `Model/__pycache__/Construct_3dim_style.cpython-38.pyc` | `Model/Construct_3dim_style.py` 的 Python 3.8 缓存。 |
| `Model/__pycache__/Construct_nasbench_style.cpython-38.pyc` | `Model/Construct_nasbench_style.py` 的 Python 3.8 缓存。 |
| `Model/__pycache__/Construct_nasbench_style.cpython-39.pyc` | `Model/Construct_nasbench_style.py` 的 Python 3.9 缓存。 |
| `Model/__pycache__/Evaluation.cpython-36.pyc` | `Model/Evaluation.py` 的 Python 3.6 缓存。 |
| `Model/__pycache__/Evaluation.cpython-38.pyc` | `Model/Evaluation.py` 的 Python 3.8 缓存。 |
| `Model/__pycache__/compute_te_nas_score.cpython-38.pyc` | 历史位置的 TE-NAS 指标缓存；当前源码在 `utils/compute_te_nas_score.py`。 |
| `Model/__pycache__/compute_zen_score.cpython-38.pyc` | 历史位置的 Zen-score 指标缓存；当前源码在 `utils/compute_zen_score.py`。 |
| `Model/__pycache__/graph_utils.cpython-38.pyc` | 历史位置的图工具缓存；当前源码在 `utils/graph_utils.py`。 |
| `Model/__pycache__/ntk.cpython-38.pyc` | 历史位置的 NTK 工具缓存；当前源码在 `utils/ntk.py`。 |
| `utils/__pycache__/__init__.cpython-38.pyc` | `utils/__init__.py` 的 Python 3.8 缓存。 |
| `utils/__pycache__/__init__.cpython-39.pyc` | `utils/__init__.py` 的 Python 3.9 缓存。 |
| `utils/__pycache__/compute_syncflow_score.cpython-38.pyc` | `utils/compute_syncflow_score.py` 的 Python 3.8 缓存。 |
| `utils/__pycache__/compute_syncflow_score.cpython-39.pyc` | `utils/compute_syncflow_score.py` 的 Python 3.9 缓存。 |
| `utils/__pycache__/compute_te_nas_score.cpython-38.pyc` | `utils/compute_te_nas_score.py` 的 Python 3.8 缓存。 |
| `utils/__pycache__/compute_te_nas_score.cpython-39.pyc` | `utils/compute_te_nas_score.py` 的 Python 3.9 缓存。 |
| `utils/__pycache__/compute_zen_score.cpython-38.pyc` | `utils/compute_zen_score.py` 的 Python 3.8 缓存。 |
| `utils/__pycache__/compute_zen_score.cpython-39.pyc` | `utils/compute_zen_score.py` 的 Python 3.9 缓存。 |
| `utils/__pycache__/global_utils.cpython-38.pyc` | `utils/global_utils.py` 的 Python 3.8 缓存。 |
| `utils/__pycache__/global_utils.cpython-39.pyc` | `utils/global_utils.py` 的 Python 3.9 缓存。 |
| `utils/__pycache__/graph_utils.cpython-38.pyc` | `utils/graph_utils.py` 的 Python 3.8 缓存。 |
| `utils/__pycache__/graph_utils.cpython-39.pyc` | `utils/graph_utils.py` 的 Python 3.9 缓存。 |
| `utils/__pycache__/myplot.cpython-38.pyc` | `utils/myplot.py` 的 Python 3.8 缓存。 |
| `utils/__pycache__/ntk.cpython-38.pyc` | `utils/ntk.py` 的 Python 3.8 缓存。 |
| `utils/__pycache__/ntk.cpython-39.pyc` | `utils/ntk.py` 的 Python 3.9 缓存。 |
| `utils/__pycache__/seed_config.cpython-39.pyc` | `utils/seed_config.py` 的 Python 3.9 缓存。 |
| `utils/__pycache__/tools.cpython-38.pyc` | `utils/tools.py` 的 Python 3.8 缓存。 |
| `utils/__pycache__/tools.cpython-39.pyc` | `utils/tools.py` 的 Python 3.9 缓存。 |
| `utils/__pycache__/tsne.cpython-38.pyc` | `utils/tsne.py` 的 Python 3.8 缓存。 |
| `utils/__pycache__/tsne.cpython-39.pyc` | `utils/tsne.py` 的 Python 3.9 缓存。 |

## 十二、需要注意的问题

| 问题 | 说明 |
| --- | --- |
| 注释乱码 | 部分中文注释显示为乱码，可能是 GBK/UTF-8 编码不一致导致，不影响多数代码逻辑，但会影响阅读。 |
| 缺失模块 | `extra_exp/freetrain_metrices/get_ntkscore.py` 引用了 `utils.compute_NASWOT_score`，当前仓库中未发现该源码文件。 |
| 历史缓存 | `Model/__pycache__/Construct.cpython-38.pyc`、`Blocks/__pycache__/Blocks.*.pyc` 等缓存对应的源码文件在当前目录中不存在，可能来自历史版本。 |
| 硬编码路径 | 部分实验脚本使用 `/home/meihongtao/...` 这类绝对路径，在本机运行前需要改成当前数据集路径。 |
| 训练依赖 | 代码依赖 PyTorch、torchvision、numpy、scipy、sklearn、matplotlib、pydantic、thop、torchsummary、torchstat 等库。 |

