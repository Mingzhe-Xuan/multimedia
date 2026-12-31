# idea_002 新颖性独立审核

**PASS，只进入动机实验。** 2027-01-01，nov002 独立检索。可保留的[提案](../proposals/idea_002.md)主张是，在固定每支完整边际擦除分布的前提下，两支活跃分组共失是否改变 GRACE 的达标率，效应能否随背景损失变化。重要性集中、包位交换和越阈率都有先例。

- [区域配对专利图 1、7–10](https://patents.google.com/patent/US20130301741A1/en) 对不同帧的空间区域配对。[Cai 等 §II](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/eruep_icc_04.pdf#page=2) 把有依赖的位平面合包。[H.264 数据分区](https://www.rfc-editor.org/rfc/rfc6184.html#section-12.4) 存在语法依赖。[GRACE 的合成路径](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/net.py#L326-L353) 则直接相加，须区分像素交互及阈值非线性。
- [Peng 等式 6](https://www.upf.edu/documents/221459052/223029037/isit2010_dist_final.pdf#page=2) 和 [Leong 等 §II](https://arxiv.org/pdf/1011.5287#page=4) 涵盖超限概率和标量集中度。[PASG](https://github.com/aalance/PASG#receiver-rules) 已按显著性分组和优先传输。PASG 仅完成文献及公开 API 核对。

只交换等容量子包 A/B，固定其他八包、参考和刷新，核对同状态输出，重放两向镜像。报告首帧及全窗口、其余八包丢失数和尾部代价。两位不同态概率从 18% 到 42%，须区分机会与每次效应。若进入实现，须用同一候选集、可调两支权重、枚举 1024 掩码的单标量超限对照。单独的活跃集合需 55+41 bit，包头内不能暗传完整排序。逻辑容量与真实字节有别。
