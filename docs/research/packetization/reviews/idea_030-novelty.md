# 030 独立新颖性审核

**PASS，限 A1 开发干预。** 独立上下文 nov030 于 2027-01-01 对[提案](../proposals/idea_030.md)核查。固定 GRACE、无反馈与冗余时，已发布局及码字摘要能否预报累计损伤接近阈值的概率，指导下一帧拆分份数，超越同信息直接学习及固定日程，仍可独立检验。

[Heng 等 §3–4](https://shiftleft.com/mirrors/www.hpl.hp.com/personal/John_Apostolopoulos/papers/EtoE_RDoptimized_MD_mode_selection_ICASSP05.pdf#page=2)按 Gilbert 状态递推期望，在 H.264 中同时改变预测、描述和冗余。[Li 等 §III–IV](https://citeseerx.ist.psu.edu/document?doi=a847f9547b48438f266d7b2e51a74de56cd3f7ad&repid=rep1&type=pdf#page=3)联合建模 Markov 路径与参考传播，[Yang、Rose B.1](https://scl.ece.ucsb.edu/sites/default/files/publications/a07_2_0.pdf#page=5)估计像素分布，[VAPOR §IV](https://users.ece.northwestern.edu/~fzhai/publications/vapor_tim06.pdf#page=5)利用均值与标准差。递推分布及风险意识均有先例。主张分布形状超越二阶矩前，A2 应补按末态匹配均值和方差的对照。

[GRACE 图 5](https://arxiv.org/pdf/2305.12333#page=6)与[实现](https://raw.githubusercontent.com/UChi-JCL/Grace/master/grace/grace_gpu_interface.py)区分可逆随机分包与标量置零。[ResiComp 表 I](https://arxiv.org/html/2502.10812v1)列出 EP5 标称值，[代码](https://github.com/wsxtyrdd/ResiComp/blob/master/network/packet_tracer.py#L78-L110)及本地协议使用同一次抽样，实际坏态自环 0.6，稳态丢失率 20%，平均连丢 2.5 包。原生初始化单列。相比 003、012、024，030 继续递推已失败的路径，刻画累计损伤概率。与 009 用帧界切断区分，与 005、028 用跨帧反转区分。

75 对分别检验四个动作对。报告等份额期望与真实失真均值，另用首帧全收行替换受损参考，保持权重，核实两历史的次帧偏好相同。执行登记的 1.50 pp、8 源与三种方向性要求。两帧中给定首动作后，历史分布可以写成一个固定的阈值查表，示例中的 TC 日程已可达到 80.64%。故 A1 的反转只是必要证据。A2 锁定同一首动作，再比较仅动作、开环预排、分末态均值、过线分层及直接预测。后续如进入 B，需说明 25 个交替日程只覆盖 3,125 种中的一部分，并报告预测时超出训练前缀的次数。
