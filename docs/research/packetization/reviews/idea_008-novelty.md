# 008 独立新颖性审核

**PASS，2027-01-01。** 独立审核者 `nov008` 同意[预登记](../proposals/idea_008.md)进入开发集诊断。有限检索中未发现前作同时冻结神经视频模型、固定每个局部格的每通道十包配额，并据当前通道的有符号邻积和包位协方差预测等初始损伤下两帧后的残留。单独声称频谱影响传播、滤波后能量或相关性可用于分组均已被先例覆盖。

- [Stuhlmüller 等 §III-B 式 7、附录 I](https://web.stanford.edu/~bgirod/pdfs/StuhlJSACJune2000.pdf#page=7) 和 [Wang 等 §III 式 2–3、7–9](https://cecs.uci.edu/~papers/icme05/defevent/papers/cr1675.pdf) 已联系初始误差谱、空间相关和运动插值对传播的作用。
- [Chizhov 等 §3.2、§4.2 式 9](https://sampling.mpi-inf.mpg.de/publications/2022-chizhov-perception/2022-chizhov-perception.pdf#page=5) 与 [FAST §3 式 3–7](https://media.contentapi.ea.com/content/dam/ea/seed/presentations/seed-id3-2024-spatio-temporal-sampling-paper.pdf#page=4) 已有符号误差位置置换和滤波核重叠目标。
- [Rombaut 等 §III-C](https://www.researchgate.net/publication/3328992_Optimization_of_Packetization_Masks_for_Image_Coding_Based_on_an_Objective_Cost_Function_for_Desired_Packet_Spreading) 与 [Zhao 等 §§2.2、3.1–3.3](https://www.researchgate.net/publication/4136914_Optimal_Interleaving_for_3-D_Zerotree_Wavelet_Video_Packets_Over_Burst_Lossy_Channels) 已按联损概率、恢复性或期望失真优化交织。
- [ReLViC §III-D](https://arxiv.org/html/2608.30202v1)、[ResPCC §5.3](https://arxiv.org/html/2608.11845v1)、[GVC-LR §III-A/B](https://arxiv.org/html/2612.08940v1) 覆盖分散、局部双射及错行均衡。对照还需说明 GVC-LR 对受损参考的限制。已核对 [GRACE 刷新与掩码](https://github.com/UChi-JCL/Grace/blob/master/grace-gpu.py#L274-L301) 和 [ResiComp 信道实现](https://github.com/wsxtyrdd/ResiComp/blob/master/network/packet_tracer.py#L83-L109)。

区别于 001 的跨通道双失和 004 的整包排序，此处固定逐通道局部配额，干预同通道内部的空间误差谱。003、006 的历史和窗口决策、002、005、007 的集中与分支配对未做这个检验。

**鉴别与限制。** 先核对配对全收重放和不筛选结果。若通过第一关，报告有符号与绝对值代理排序相反的锚点、非零符号置乱、相位敏感性及实际传播。加入 GVC-LR 错行规则的十包移植作强对照。初始误差匹配有选择偏差，潜域与像素域的空间尺度不同，同一模板也能影响跨通道共失。仅有即时失真差或几何分散优势不支持传播主张。
