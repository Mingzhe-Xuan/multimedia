# 024 新颖性独审

**PASS，可做开发干预。** 独立审核者 nov024 核对了[提案](../proposals/idea_024.md)、原文、上游和本地实现。固定真实受损前缀与擦除事件，前帧两动作均达标时，最近两次分包的交互是否足以指导本帧聚散选择，可以独立证伪。分层只在训练标签中使用，保留全体样本的主效应与计分。

[GRACE §3、§4.2、§5.2 图 10](https://www.usenix.org/system/files/nsdi24-cheng.pdf#page=7)与[固定源码 610–715 行](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace-gpu.py#L610-L715)已有连续损伤测试与参考递推。[Fayaz 等 §III-A 图 3](https://arxiv.org/html/2607.07823v1#S3.SS1)做瞬时擦除与全收后继。[ReLViC §III](https://arxiv.org/html/2608.30202v1#S3.SS4)研究同步、分散与依赖。

[Masala 等 §3–4](https://scl.ece.ucsb.edu/sites/default/files/publications/a04_1_0.pdf)按切片依赖修正收失概率并用 ROPE 递推像素矩。[Imtiaz 与 Kamran §3.5.1](https://www.mdpi.com/2079-9292/16/1/112)用前次动作与丢包特征做 FEC。[Schulte 等 §5.2](https://arxiv.org/pdf/1202.4177#page=9)已有历史条件动作价值差，[Park 等 §2、§5](https://arxiv.org/html/2510.07501v1#S5)已有多阶段存活分层。创新主张仅限前一帧双达标层对相邻分包的作用。

003 用干净与公共受损参考，006 在窗首二选，012 一次切换，016 干净起点加全收后继。[019](../experiments/idea_019.md)也有相邻交互，但前臂恢复全部残差、后臂只操纵局部残差。

最小区分沿用真实四路径同后缀，排除前帧得分并核对全交互与直接拟合恒等式。另须分解严格偏好反转与余量方向。通过前两关后加一个同折对照，以双达标覆盖率代替指示量，检查是否仅靠缩小交互项。双差为正不保证偏好反转。原图 MSE 小也不能证明参考接近干净重建。
