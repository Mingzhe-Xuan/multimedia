# idea_001 新颖性独立审核

**PASS，只进入动机实验。** 2027-01-01，nov001 独立检索。针对[提案](../proposals/idea_001.md)，可保留的主张是跨源标定能预测同容量同可靠条件下，哪些运动通道应当同位合包，哪些应错位分包。检索范围内未见完全相同的因果预测。

- [Liang 等 §§2–3](https://web.stanford.edu/~bgirod/pdfs/LiangAsilomar2002.pdf#page=2) 已用单失相关项预测跨帧交织失真，[Chakareski 等式 2–3](https://web.stanford.edu/~bgirod/pdfs/Chakareski_ICASSP04.pdf#page=2) 已用重解码估计条件增量。[Zhang 等式 2–3](https://arxiv.org/pdf/2009.11729#page=4) 已定义背景平均下有符号二阶差分。
- [Rombaut 等 §III-C](https://telin.ugent.be/~sanja/Papers/packetization_TIP08.pdf#page=5) 已依恢复邻域优化同包掩码，使用插值权重绝对值。[SemPA-GBeam §III-A](https://arxiv.org/html/2504.19591v1#S3) 优化等可靠语义包的非加性效用。[ResPCC 的实现](https://github.com/starrynight314/ResPCC/blob/b6683677430a0409c4f68ddf7b201025ced03468/models/utils.py#L147-L186) 固定四通道交换，行列顺序和论文式 11 不同。

J 的单失项抵消，须用分开的标定源和复核源，独立背景、分 p 报告。单失 RGB 扰动的带符号内积在扰动可加时能完全预测 J，是必需的机制对照。须区分正项、绝对值、通道标签打乱及随机相位的效果。若局部干预通过，再用真实整包擦除验证多通道共失与参考传播。
