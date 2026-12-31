# 复用依据

| 来源 | 当前用途与边界 |
|---|---|
| [GRACE 论文](https://arxiv.org/abs/2305.12333) 与 [14f1721 评测脚本](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace-gpu.py) | 视频主实验。使用原始模型、I 帧与刷新块，另接逻辑包擦除。默认 INDEX 只有八行，完整 zip 中的 testvideos 才是 61 个视频 |
| [GRACE 的实际 P 帧对象](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/grace_gpu_interface.py) | GraceBasicCode.apply_loss 逐元素置零，独立判断刷新块。接入时需直接作用于运动与残差的拼接向量 |
| [GRACE 早期稿 §3.2](https://arxiv.org/pdf/2210.16639) | 图 6 的连续块和交织作为额外规则移植。论文包含不同训练方式，原图中的差异不能直接当作固定权重的策略效果。跨通道的具体相位未给出，明确登记本项目选取的操作定义 |
| [ReLViC 公式 12–16 及图 13–14](https://arxiv.org/html/2608.30202v1) | 固定置换取模、网格与 QLDS。Row-interleaved 按行内位置循环，整行循环分组保留为额外对照。原公式在尺寸与包数不整除时需按共同容量调整边界 |
| [ResiComp 论文](https://arxiv.org/abs/2502.10812) 与 [4db1d6e 推理代码](https://github.com/wsxtyrdd/ResiComp/blob/4db1d6ef7f429a7e06c5e506f961b8fd015800fa/net/resicomp.py) | 复用量化、预测缺失值、合成、包内似然和原始 QLDS 对照。原脚本只给估计 BPP |
| [ResiComp 轨迹实现](https://github.com/wsxtyrdd/ResiComp/blob/4db1d6ef7f429a7e06c5e506f961b8fd015800fa/network/packet_tracer.py) | 保留可逐事件对照的上游轨迹。EP2、EP3、EP5 中 p+q 大于 1，实测必须与代码分支推导值比较 |
| [ReLViC](https://arxiv.org/abs/2608.30202) 与 [Every Packet Counts](https://arxiv.org/abs/2608.11096) | 借鉴空间布局和通道交织，移植版不宣称复现完整模型 |
| [PASG](https://arxiv.org/abs/2612.09786)、[WVTC](https://arxiv.org/abs/2608.08698)、[Semantic-Aware NVC](https://arxiv.org/abs/2609.16279) | 逐案核查动态分组、混合布局、分配与保护的作用，审核者仍需独立检索 |

上游源代码和模型由研究环境单独下载。本仓库不再分发其内容。使用 GRACE 的研究出版物依其 [LICENSE](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/LICENSE) 致谢。
