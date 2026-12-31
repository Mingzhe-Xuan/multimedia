# idea_005　独立新颖性审核

**PASS，仅进入开发集动机实验。** nov005 于 2027-01-01 在独立上下文检索核对[预登记主张](../proposals/idea_005.md)。有机会区分先例的预测是，在等可靠、无额外保护的冻结神经码上，入选多少通道、由几个包承载和包间距共同影响达标率。不同内容需要的最低留存份数改变时，连续发送的收益应当变号。

- [Masala 等，§III-B(3) 图 6](https://media.polito.it/web/res/2011/02/Masala_Optimized_H264_Pipeline_Forwarding_TrMM_Aug09.pdf#page=7) 已按失真降序填包并优先保障部分包。[Leong 等，§II-C 图 3](https://arxiv.org/pdf/1011.5287#page=6) 已分析冗余恢复阈值下的分配宽度，最优值可在两个极端之间。
- [Zhao 等，§2.1–2.2 及 §3.2](https://www.researchgate.net/publication/4136914_Optimal_Interleaving_for_3-D_Zerotree_Wavelet_Video_Packets_Over_Burst_Lossy_Channels) 已对 Markov 邻包状态积分并交换包序。[WVTC 式 10–15](https://arxiv.org/pdf/2608.08698#page=4) 使用共享种子、配额和集中惩罚。[SemPA-Look 式 6–7](https://arxiv.org/pdf/2506.19451#page=4) 已考虑等包长下非加性效用，独立擦除时包位可交换。这些单项均不能独立作为新意。
- 已核对 [GRACE 图 5](https://www.usenix.org/system/files/nsdi24-cheng.pdf#page=7)、[原脚本](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace-gpu.py#L628)及 [ResiComp 信道](https://github.com/wsxtyrdd/ResiComp/blob/4db1d6ef7f429a7e06c5e506f961b8fd015800fa/network/packet_tracer.py#L83-L108)。其他方法未核实官方实现，须标明移植。
- 独算平稳 EP6 的 456 相对 159 至少收到 1、2、3 份的概率差为 −8.050、−5.153、+13.203 个百分点。只有后两类硬阈值且固定外围时，两种包序间任意选择较最强固定最多约 +3.71 个百分点。必须另证扩大集合与改变宽度的贡献。实测要记录非门槛型曲线。
- 最小区分实验在同一内容和相同公共随机流下分别固定宽度、入选集合与完整成员。强对手应含同字典同搜索空间的 Markov 加性越阈、连续失真、IID 经验曲线、递减填包、仅改变宽度、仅改变间距及全体公共方法。分别核对平稳起点、同丢失数打乱、刷新收失和前缀状态。若固定成员换序已能解释全部收益，不能归因于联合决策。
