# 009 独立新颖性审核

**PASS，2027-01-01。** 独立审核者 `nov009` 同意[预登记](../proposals/idea_009.md)进入开发集 A。可证伪的贡献限于相同核心集合及同一对递推帧。交换一半核心与补位标量，是否足以让两次擦除对第二帧达标的交互换号，并使不同包序各有其适用条件。

- [Espina 等，BroadNets 2008 §III 图 4–5](https://www.tlm.unavarra.es/~eduardo/papers/20080908-Broadnets.pdf#page=4) 已明确分析同一 GOP 两次丢失影响后续帧的集合重合。整帧聚合、硬失守假设与此处的部分可用不同。
- [Feamster 与 Balakrishnan，Packet Video 2002 §2.2](https://www.researchgate.net/publication/2548899_Packet_Loss_Recovery_for_Streaming_Video) 已将 PSNR 阈值、可用帧率和前缀依赖联系起来。
- [Liang 等 §IV–V](https://web.stanford.edu/~bgirod/pdfs/LiangCSVT2008.pdf#page=9)、[Zhao 等 §§2.1–3.3](https://www.researchgate.net/publication/4136914_Optimal_Interleaving_for_3-D_Zerotree_Wavelet_Video_Packets_Over_Burst_Lossy_Channels) 及[距离交织专利图 9–14](https://patents.google.com/patent/US20130301741A1/en) 已覆盖相邻丢失、误差相关和交织。在同一帧对上主动改变主包内容比例，检验二值交互翻转，仍可区分这些工作。
- 对照 [GRACE 原脚本](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace-gpu.py#L632-L671) 与 [ResiComp 信道代码](https://github.com/wsxtyrdd/ResiComp/blob/master/network/packet_tracer.py#L83-L109) 确认受损参考、独立刷新及 EP6 先转移后观察。[WVTC §III-B/C](https://arxiv.org/html/2608.08698v1) 涉及衰落块内的重要性集中，未检验同一链路上两帧靠近何时有利。

保留主干预和不筛样本的四格积分，另附连续失真交互。共同失守变号只出现在达标位时，机制解释限于阈值。镜像匹配后双收差约 2.782 个百分点，8 对理想翻转的单独贡献只有约 0.59 个百分点。若进入 B，可比较由左右槽位收失计算的镜像权重与交互乘积，并加入反向配对和直接回归对照。池内 002、004、005 分别研究同帧分支、成员不变的包序及单帧宽度。006 近似硬前缀，无法单独支持本题的反向预测。
