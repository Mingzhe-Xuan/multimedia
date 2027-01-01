# 026 独立新颖性审核

**PASS，仅进入开发集动机首筛 A。** 独立上下文 nov026 于 2027-01-01 查核[提案](../proposals/idea_026.md)。限定主张是在固定每点三包配额、运动与外围映射后，考察残差分组能否通过三层 IGDN 的输入依赖增益改变三次单失平均校正误差，并使共同偏差选择 J 胜过同前向即时损伤选择 T。

[GRACE 图 5](https://arxiv.org/pdf/2305.12333#page=6)、[Every Packet Counts §3.4](https://arxiv.org/html/2608.11096v1#S3.SS4)、[ReLViC §III-D.1](https://arxiv.org/html/2608.30202v1#S3.SS4)分别覆盖随机切分、通道交织和空间分散。[Ballé 式 4](https://arxiv.org/pdf/1611.01704#page=13)、[Duan §III-C](https://arxiv.org/pdf/2202.13209#page=3)、[Ma §4](https://arxiv.org/pdf/1609.08017#page=4)已涉及增益、近似可加性及遮挡下期望偏差。[Zhang 等 §3](https://scl.ece.ucsb.edu/sites/default/files/publications/a00_8_0.pdf#page=3)和 [Liang 等 §3](https://web.stanford.edu/~bgirod/pdfs/Liang_ICASSP03.pdf#page=2)已有矩与误差传播相关性。017 研究运动互补偏差，019 利用前帧符号，023 用脉冲筛通道。未见相同自然码字下的校正增益锁定和同前向竞争。

已核对冻结的[合成器](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/subnet/synthesis.py#L14-L35)、[IGDN](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/subnet/GDN.py#L72-L89)及[解码加法](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/net.py#L339-L356)。锁定增益后仿射不变量及近似权重 1.176 可成立。正内积仅能说明误差沿缺失方向增加。对单失输入 w，另锁自身增益，令 b 为表外背景，分别核对背景偏移和已收两份在锁全收与锁自身增益下的贡献投影。只有两份均同向减弱才支持标题中的同步减弱。单列 q=0,1 以识别跨位置配对。若进入 B，交换 J/T 前缀参考分离历史传播。若同选、拼接失效或 T/E 解释了收益则按登记止损。
