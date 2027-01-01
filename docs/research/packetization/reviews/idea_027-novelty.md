# 027 独立新颖性审核

**PASS，仅进入开发动机实验。** 独立上下文 nov027 于 2027-01-01 审核[预登记](../proposals/idea_027.md)。可检验差异是冻结 GRACE，保持每区每通道配额与可移动部分的三种缺失掩码不变，通过循环重标改变哪些区的最坏形变会同时出现，观察五帧递推达标率。

[GRACE 早期稿 §3.2–3.3](https://arxiv.org/pdf/2210.16639#page=6) 已讨论最坏损失、敏感度与重要元素分散，[最终稿 §3](https://arxiv.org/pdf/2305.12333#page=6)采用可逆映射。[NeuralMDC 图 4](https://arxiv.org/html/2412.07922v1#S3.SS3)、[ReLViC 式 11–16](https://arxiv.org/html/2608.30202v1#S3.SS4) 和 [Every Packet Counts §3.3–3.4](https://arxiv.org/html/2608.11096v1#S3.SS4) 覆盖分支敏感性、空间分散及通道均衡。[Liu 等 §2](https://arxiv.org/pdf/2212.06060#page=3) 和[实现](https://github.com/yihao6/digital_diffeomorphism#python-usage)已有四向行列式，等于有向三角形面积两倍。[Haus 式 1](https://arxiv.org/pdf/1407.6475#page=1)及[顺序贪心 §3.2](https://arxiv.org/pdf/1910.12504#page=14)已有行和优化。几何量和优化算法本身均有先例。

固定提交按本地副本查核[运动合成](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/subnet/synthesis_mv.py#L9-L57)、[解码](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/net.py#L325-L356)及[采样](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/subnet/endecoder.py#L55-L79)。内部 011、013、017 研究跨区共失、同点配对及相位变化，未固定三份局部掩码来检验面积峰值分摊。

最小鉴别为同一 195 帧的三种真实单失及 585 个 IID30 递推帧。A、E、Q、Z 按登记阈值。另用一阶位移差、全局相位 +1/+2 和 32 像素带外作机制检查。四级卷积及相邻差分的影响半径可达 31 像素。仅预报好转、真实拼接未改善，或优势可由普通差分或物理包位解释，均不能归因于面积。第一关过后仍需同信息直接拟合与最强对照复核。
