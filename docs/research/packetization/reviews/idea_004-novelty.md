# idea_004 新颖性独立审核

**PASS，只进入动机实验。** 2027-01-01，nov004 独立检索。[提案](../proposals/idea_004.md)可保留的差异是整包成员不变，同帧不同包对的越阈方向相反，结合外部损失背景选择等容量包序。

- [Zhao 等 §§2–3](https://www.researchgate.net/publication/4136914_Optimal_Interleaving_for_3-D_Zerotree_Wavelet_Video_Packets_Over_Burst_Lossy_Channels) 已在 Markov 邻包状态下积分并优化发送顺序，完整目标允许交互。[Chakareski 等 §§III-B、IV](https://web.stanford.edu/~bgirod/pdfs/Chakareski_CSVT05.pdf#page=4) 与 [RaDiO](https://www.struga.org/Jakov/projects/researchAdvancedRaDiO.htm) 已建模非加性调度和高阶失真。二阶差分本身不新。
- [Liang 等图 4–5](https://web.stanford.edu/~bgirod/pdfs/LiangCSVT2008.pdf#page=9) 已说明一丢即整帧失效时集中可能有利。[Choi 与 Shin](https://www.sciencedirect.com/science/article/pii/S0140366406000776) 和[交织专利图 2](https://patents.justia.com/patent/20250126320) 已考虑单包优先级和空间聚簇。Choi 仅核到公开部分，经典方法须标作移植。

在相同选项、模型预算和掩码概率下，增加按预测单失连续损伤相加后过阈、再对掩码积分的基线。纯加性损伤也可能出现双符号，不能把符号共存当作神经交互。核对四槽平衡交换差及外部掩码加权，留源预测。IID 全掩码期望严格归零，有限轨迹允许波动。分开 EP6 与平稳初态，只把单帧松弛界用于单帧诊断。
