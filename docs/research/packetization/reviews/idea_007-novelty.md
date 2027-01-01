# 007 独立新颖性审核

**PASS，2027-01-01。** 独立审核者 `nov007r` 同意[预登记](../proposals/idea_007.md)进入诊断 A。潜在贡献在于同帧局部决策。在冻结解码器、同等包可靠性、固定逐通道配额与残差映射下，能否只用当前的量化特征判断哪些运动区域适合共失、哪些适合打散。

| 已有工作 | 重叠与可区分的预测 |
|---|---|
| [Fayaz 等，§III–IV，图 5–7](https://arxiv.org/html/2607.07823v1) | 空间 16 区与特征 8 组已有直接比较，分别训练了擦除感知模型。007 在同一帧内对局部运动做配对干预 |
| [Mortaheb 等，§II-B–D，图 3](https://arxiv.org/html/2609.16279v1) | 固定空间区与通道切片组合，学习保护等级。007 的局部干预保持每个标量三成擦除率，只改变共同丢失概率 |
| [ReLViC §III-D1，图 13–14](https://arxiv.org/html/2608.30202v1)、[TokJSNC §III-D，图 5](https://arxiv.org/html/2610.21166v1) | 已比较统一集中、空间与时空分散布局。须证明基于局部响应的选择优于统一规则 |
| [Im 与 Pearmain §3](https://www.cecs.uci.edu/~papers/icme06/pdfs/0001445.pdf#page=2)、[Girod 式 1](https://web.stanford.edu/~bgirod/pdfs/Girod_Multihyp_Feb2000.pdf#page=1) | 已有隐藏失真排序及位移误差与纹理的关系。需要排除只按全失损伤、能量或纹理排序就能得到相同收益 |
| [GRACE 官方代码](https://github.com/UChi-JCL/Grace/blob/master/grace-gpu.py#L275-L289)、[ResiComp 实现](https://github.com/wsxtyrdd/ResiComp/blob/master/net/resicomp.py#L394-L411) | 逐标量遮挡与按空间位置跨通道共失的粒度不同。007 运动假设直接在 GRACE 检验 |

前四篇工作未检得可核实的对应公开实现，判断限于论文。001 以通道对的有符号交互为单位，007 以有限幅度的整区擦除为干预单位。

**必要区分。** 分别报告每个种子和交集的同一帧内正负并存次数。用现有干预额外比较只根据部分擦除损伤预测的两种排序。若进入 B，同帧交换 H 与 L 的整套标签，保持另外 44 区与残差逐项不变。检查每组同时干预 16 区的空间外溢、中心与外环、干净重建目标和刷新覆盖。十个循环掩码只有恰丢三包这一种丢数，局部指标不能等同于 IID30 视频达标率差，也不能由此直接推断运动错位。
