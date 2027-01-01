# 014 独立新颖性审核

**PASS**，2027-01-01。独立审核人 nov014 仅准许[开发诊断 A](../proposals/idea_014.md)。尚无性能裁决。

[NeuralMDC 图 4](https://arxiv.org/pdf/2412.07922#page=4)分别对 GRACE 的运动、残差做擦除，另一支完整。[Liang 等 §3–4](https://web.stanford.edu/~bgirod/pdfs/Liang_ICASSP03.pdf#page=2)建模跨帧损失的误差交叉项，Claire 已有负相关。[Im 与 Pearmain §3](https://www.cecs.uci.edu/~papers/icme06/pdfs/0001445.pdf#page=2)和 [Reparo §3.2.2](https://arxiv.org/html/2305.14135v3#S3.SS2.SSS2)也分别覆盖隐藏效益和交织。负内积、棋盘、单支重要性均已有先例。

保留的具体预测是固定参考、单支掩码分布和边际载荷，仅将两包内的残差标签整组交换。同位双失有机会同时胜过错位和两个单失。001、002、011 未单独操纵这一相位。核对[预测和相加](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/net.py#L299-L356)、[裁剪](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/grace_gpu_interface.py#L75-L84)和 [decode_frame 刷新覆盖](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace-gpu.py#L440-L500)。本地核对 BPG 覆盖在第 498 行。

先做 225 个背景的九格双时刻干预，用实际单失 MSE 构造加性估计 D(M)+D(R)−D(B)，逐例比较达标翻转。另报原精度、裁剪和刷新不同阶段，避免把阈值效应当作抵消。若通过再按计划比较能量和移位对照，警惕 J 只筛到真实运动边缘。全收后继不能外推到真实窗口。
