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

## 评审时需要区分的干预

| 已有研究 | 核查重点 |
|---|---|
| [Reparo 图 3](https://arxiv.org/html/2305.14135v3) 与 [NeuralMDC 图 4](https://arxiv.org/html/2412.07922v1) | 四包奇偶网格和交织描述提供空间分散对照。描述、潜在特征单元、实际网络包属于不同层次，移植时只比较布局 |
| [Burst-loss-resilient packetization of video](https://pubmed.ncbi.nlm.nih.gov/21435974/) | 在传统视频中已考虑发送顺序相近的宏块在空间中应远离。新方案须解释神经特征、实际恢复过程或新约束让哪一项结论发生改变 |
| [Im 与 Pearmain，ICME 2006，第 3 节及图 3](https://www.cecs.uci.edu/~papers/icme06/pdfs/0001445.pdf) | H.264 的 FMO 已估计一个宏块送达给自身及相邻宏块错误隐藏带来的失真改善，再按比特预算选高优先级组。局部可恢复性的概念已有前例，等可靠逻辑包与神经解码的差异须能产生独立预测 |
| [van der Schaar 与 Turaga，第 3–5 节](https://www.ece.ucdavis.edu/~akella/282S05/adaptivepacketization_final.pdf) | 按内容和信道将同一时空子带的多个编码块聚合，并联合优化包大小与 MAC 重传。估计单块丢失会影响哪些帧也已有先例。公平对照需明确本项目没有额外重传且逻辑容量固定 |
| [PASG](https://arxiv.org/abs/2612.09786) | 冻结图像模型的显著性分组、依赖重放和差异保护。若主张按重要性分包，须单独对比同预算的重要性排序，并隔离保护资源和 ROI 评价口径 |
| [WVTC](https://arxiv.org/abs/2608.08698) | 结构与预测 token 混排、时域新颖度及信道感知调度。要区分包内容、发送时机、编码调制和接收模型的贡献 |
| [Semantic-Aware NVC](https://arxiv.org/abs/2609.16279) | 特征重要性与多可靠性流联动。在所有逻辑包同等可靠的条件下，不能直接沿用其分级保护收益 |
| [Every Packet Counts](https://arxiv.org/abs/2608.11096) 与 [ResiGLC §III-E](https://arxiv.org/html/2608.19590v1) | 通道间重分配、步长交织与空间 QLDS 已有先例，另需分离熵上下文和恢复器训练 |
| [Semantic Packet Aggregation](https://arxiv.org/abs/2506.19451) | 不同任务也已有依赖感知分组与前瞻搜索。审核以问题和机制的重叠为依据，区分文本相似度与视频参考传播的约束 |
| [Feature Partitioning，§II 与图 3](https://arxiv.org/html/2511.16983v1) | 先定义通道、空间位置或 token 内部的分割单位，再随机打散这些单位。比较分割轴和单位间的置换时应一次只改变一个因素。需要改变表示的语义均衡模块单独讨论 |
| [ResPCC，§5.3 公式 7–11](https://arxiv.org/html/2608.11845v1) | 点云锚点先做 Morton 排序，在 2×2×4 块内用固定双射交换通道子索引和空间坐标。跨空间和通道交织本身已有先例。迁移到视频时应检验运动残差、可用上下文或时间依赖是否改变了预测 |

此表提供检索起点。每名提案人和独立审核者仍需检索原文，写清楚具体重合、可检验差异和针对性实验。
