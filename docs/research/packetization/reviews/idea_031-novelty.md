# 031 独立新颖性审核

**PASS，允许 A0–A1。** 独立上下文 nov031 于 2027-01-01 审核[提案](../proposals/idea_031.md)。固定 GRACE 和通道配额时，根据同帧自然有符号整数四元组出现频数，改变指定部分删去且其余非零坐标恰好留下的联合概率，仍有独立检验空间。

[GRACE §3、图 4–5](https://www.usenix.org/system/files/nsdi24-cheng.pdf#page=7)已有真零歧义与可逆随机分组。[置零](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/grace_gpu_interface.py#L28-L37)、[分支拆分](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/grace_model.py#L110-L132)、[运动合成](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/net.py#L325-L351)表明接收端知道掩码，运动解码器只见数值。四项值相等不能证明整层误认。

[SCR 与 MCA §3.2–3.3](https://arxiv.org/html/2501.11263v1#S3.SS2)和[实现](https://github.com/NJUVISION/LossResilientLIC/blob/main/models/LRLIC_wo_Prog.py#L537-L552)重排四通道并显式融合掩码。[多描述量化索引分配式 5–6、19](https://doi.org/10.1109/TCOMM.2003.809727)按源先验与收失概率优化重建风险。[ReLViC](https://arxiv.org/html/2608.30202v1#S3.SS4)、[ResiComp](https://arxiv.org/html/2502.10812v1#S3.SS3)和[Every Packet Counts](https://arxiv.org/html/2608.11096v1#S3.SS4)已有遮蔽、空间分散或通道能量均衡。001、013、017、020、027 未检验保留项的整数身份及目标频数。

提案例子中 F3 与 F6 的组大小和全零概率相同，指定转变概率分别为 0 与 0.21，F14 为 0.147。另把保留概率换成按保留坐标数计，仍保留删留冲突判零，检查保留组共收能否改变选择。Z、E 应均选 F14。F0 可直接消灭部分碰撞，故部分碰撞下降只作机会筛查。A1 要求下降至少 10%、至少六源下降。A2 要求同支撑、相近干净位移的错配对照和真实整幅端点误差相对最强同配额对照下降至少 5%。保留完整路径与同场最强对手门槛。
