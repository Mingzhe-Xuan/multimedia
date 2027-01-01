# 021 新颖性独审

**PASS，进入开发诊断。** nov021 审核[预登记](../proposals/idea_021.md)。在等边际可靠的突发信道上，两端分别倾向不同支路，近端补包利用条件送达补足缺口。若只比反向好，不能说明偏置本身有用。

[GRACE 图 5](https://www.usenix.org/system/files/nsdi24-cheng.pdf#page=7)与[原脚本](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace-gpu.py#L622-L631)涉及随机分散和置零。[NeuralMDC 图 4](https://arxiv.org/html/2412.07922v1#S3.SS3)有单支损伤实验。[WVTC §III-B/C](https://arxiv.org/html/2608.08698v1#S3.SS2)已有配额混排与 CSI 调度。[Flierl 等 §5.3](https://www.epfl.ch/labs/lts4/wp-content/uploads/2018/10/jasp05.pdf)讨论低运动和不均分，[Leong 等 §I-A](https://arxiv.org/pdf/1011.5287#page=2)和 [Kalman 与 Girod §2–3](https://web.stanford.edu/~bgirod/pdfs/KalmanICIP04.pdf)研究阈值及接收集合。尚未看到同时保持同侧并集并验证双向补足的实验。

F−X 与 004 包序、005 宽度及 016 两支作用有重合。必须核查 F−U 同侧逐坐标并集不变，以及 F−H 排除端包偏置。按[ResiComp 表 I](https://arxiv.org/html/2502.10812v1#S5.SS1.SSS4)和[信道源码](https://github.com/wsxtyrdd/ResiComp/blob/master/network/packet_tracer.py#L83-L109)核对平稳条件送达率 0.817287、0.372497。36 个起点的关键四格符号和至少 8。切断后归零属于代数校验。

由于入表两支为 11、23 个通道，F 和 X 在关键格的入表数量会变动。若首关通过，增加将标签打乱成同规模两组的对照，保留槽内总量与排列。伪分组同效时不可声称来自真实运动与残差的互补。
