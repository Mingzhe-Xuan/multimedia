# 022 新颖性独审

**PASS，仅启动开发干预。** nov022 核查[提案](../proposals/idea_022.md)。在同一历史误差下保持每个运动标量的边际丢失率不变，只改变其在当前帧的共同擦除结构。003 侧重历史和选档，008 改变传入误差，007 用干净参考检验局部损伤。

[Wang 等 §III Case I 式 2、4–8](https://cecs.uci.edu/~papers/icme05/defevent/papers/cr1675.pdf#page=2)已经推导插值滤波、误差相关性与衰减。[Yang 与 Rose §III-B](https://scl.ece.ucsb.edu/sites/default/files/publications/a10_1_0.pdf#page=4)直接优化运动补偿以抑制漂移，改动编码且用整帧一包。[AMISP §III](https://www.epfl.ch/labs/lts4/wp-content/uploads/2018/10/csvt01.pdf#page=4)沿运动追踪损伤，用于切片、刷新与保护。[GRACE 图 5](https://www.usenix.org/system/files/nsdi24-cheng.pdf#page=7)、[NeuralMDC 图 4](https://arxiv.org/html/2412.07922v1#S3.F4)、[ReLViC 图 13–14](https://arxiv.org/html/2608.30202v1)未见按名义插值几何决定运动潜变量共失区的同参考交叉干预。

[端点网格](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/subnet/endecoder.py#L55-L79)与 [PyTorch 默认设置](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/nn/functional.py#L4661-L4670)、[CUDA 坐标反归一化](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/cuda/GridSampler.cuh#L19-L28)会产生位置依赖。[补偿器](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/net.py#L95-L99)还直接接收原参考，须考虑[刷新覆盖](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace-gpu.py#L468-L499)。

沿用 A0–A2。建议固定采样邻域交叉套用两种小数权重，再互换邻域。若方向消失，不能把局部误差取样差异归于插值强度。以实际网格、误差传递量和全部 432 对双重差为准。
