# 012　独立新颖性审核

**PASS**　2027-01-01，独立审核者 nov012。保留[预登记](../proposals/idea_012.md)的核心预测，在无反馈、冻结 GRACE、相同 IID 和集中帧数下，用窗首特征与纯分散的逐帧达标曲线选择切点，再与逆序真实回放比较。

- [Koumaras 等 §IV-A(2)](https://www.iariajournals.org/networks_and_services/netser_v1_n1_2008_paged.pdf#page=35)已有初始参考成功率乘后续 P 帧连续收齐概率几何和。公式本身没有新意。此处把切换时仍然达标视作状态，把收到一个核心包视作近似维持该状态，二者都能被真实混合解码推翻。
- [Heng 等 §§2–4](https://shiftleft.com/mirrors/www.hpl.hp.com/personal/John_Apostolopoulos/papers/EtoE_RDoptimized_MD_mode_selection_ICASSP05.pdf#page=2)切换多描述编码模式，[Zhang 等](https://scl.ece.ucsb.edu/sites/scl.ece.ucsb.edu/files/publications/a01_4_0.pdf#page=1)利用未来帧优化宏块。[ReLViC §III-D](https://arxiv.org/html/2608.30202v1#S3.SS4)和[Fayaz 等](https://arxiv.org/html/2607.07823v1#S4)涉及依赖长度、通道分组和后续恢复。未见相同码字及集中次数下的同一检验。
- [GRACE §5.2 图 10](https://www.usenix.org/system/files/nsdi24-cheng.pdf#page=11)与[上游代码](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace-gpu.py#L654-L715)支持压力测试和窗口递推。003 用历史，006 在两端中选，009 操纵跨帧共失，均与本题不同。

首关仅作机会筛查。附加同特征的无状态对照，后缀按每个绝对帧位的主包连续送达概率求和，替代依赖切换时达标状态的后缀。若收益相近，需限制归因。主要混杂包括三次实际收包的偶然性、内容变化、丢包后的恢复及全部送达仍失分。
