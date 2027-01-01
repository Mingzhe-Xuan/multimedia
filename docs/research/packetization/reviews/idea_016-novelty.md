# 016 独立新颖性审核

**PASS**，2027-01-01，独立审核人 nov016。仅允许[开发动机诊断](../proposals/idea_016.md)。

[010 的 C 和 U](../../../../packetization_studies/probes/recover.py)已包含整支集中和混合布局，且做过窗首三选。016 通过和零位交换保持另外 12 个通道与另一支位置，研究两支分别集中的条件效应。002 只交换整包编号。003、006、012 都不能代表这里仅凭当帧信息反复换档的对照。

[GRACE 图 5](https://www.usenix.org/system/files/nsdi24-cheng.pdf#page=7)、[NeuralMDC 图 4](https://arxiv.org/html/2412.07922v1)和 [Fayaz 等 §III–IV](https://arxiv.org/html/2607.07823v1)已研究支路敏感性及损伤后继。[Heng 等 §2–4](https://shiftleft.com/mirrors/www.hpl.hp.com/personal/John_Apostolopoulos/papers/EtoE_RDoptimized_MD_mode_selection_ICASSP05.pdf#page=2)及 [VAPOR 式 6、11、13](https://users.ece.northwestern.edu/~fzhai/publications/vapor_tim06.pdf#page=4)已有条件损伤与方差建模。[Halpern 与 Leung §3](https://www.cs.cornell.edu/home/halpern/papers/mwr.pdf#page=10)的加权最小最大遗憾在两种点状态下已能给出这里的排序。创新限于用同一已发决策下送达与失守的分支机会差异指导当前重选。

保留 R 与 U、两端、反向 M、直接学习、同准入加权平均，补 U 同规则和无准入。仅有两个动作时，忽略浮点平局，最小最大与加权平均必同选。若分歧后所有帧也凑不出净增 57 项即停。即使 A 的两项正差成立，也可能只因固定焦点状态下接收有效量增加。不能忽略另一状态、两支相关及真实前缀。
