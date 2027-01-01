# 013　独立新颖性审核

**PASS**　2027-01-01。独立审核者 nov013 允许按[原提案](../proposals/idea_013.md)进入固定干预。

- [Channappayya 等 §§4–5、图 2](https://live.ece.utexas.edu/publications/2005/scp-2005-icip-frames.pdf#page=3)已讨论二维信号的四向量、正交基、按行打包与双擦除失真，改变的是量化前展开和恢复算子。[Goyal 等 §4.3](https://math.mit.edu/~kelner/publications/GKK_ACHA2001.pdf#page=21)分析紧框架、正交擦除与系数组合。四选二、谱指标和正交互补均有先例。
- [GRACE 图 5](https://www.usenix.org/system/files/nsdi24-cheng.pdf#page=7)及[运动合成器](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/subnet/synthesis_mv.py#L8-L57)和[解码路径](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/net.py#L325-L356)可在不改非线性合成和补零恢复的条件下读取有符号脉冲响应。保持逐点标签和逐通道配额，按此响应与当前值改变相邻包的通道配对，要求位移和过线同时改善。
- [ReLViC §III-D1](https://arxiv.org/html/2608.30202v1#S3.SS4)、[Every Packet Counts §§3.3–3.4](https://arxiv.org/html/2608.11096v1#S3.SS4)和[ResPCC §5.3](https://arxiv.org/html/2608.11845v1#S5.SS3)已有空间分散、通道重分配及固定局部置换，未见上述条件预测。[ResPCC 仓库](https://github.com/starrynight314/ResPCC)未逐行核实。

首跑前附加两项鉴别，不更改原门槛。用间隔 4 的三丢对照把每个点损失 0、1、2 槽的十次频数匹配为 2、4、4，额外 2,250 次。用相同配对结果加入最小化对内响应内积和的选择，检查反向抵消能否解释方向效应。计入原预算。
