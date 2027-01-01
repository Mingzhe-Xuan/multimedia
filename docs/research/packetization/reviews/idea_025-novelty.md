# 025 独立新颖性审核

**PASS，仅进入开发集动机实验。** 独立上下文 nov025 于 2027-01-01 查核[提案](../proposals/idea_025.md)。限定主张是在固定通道配额 4/2/1/1、主包位置、边际可靠度的条件下，利用只收不同主包后第二份补量的达标增益，决定两份补量共同靠近哪一端。受损参考上的迁移尚待验证。

[Liang 等 §3.2](https://web.stanford.edu/~bgirod/pdfs/LiangAsilomar2002.pdf#page=3)已有失真感知重排，[Heng 等 §3–4](https://shiftleft.com/mirrors/www.hpl.hp.com/personal/John_Apostolopoulos/papers/EtoE_RDoptimized_MD_mode_selection_ICASSP05.pdf#page=2)按 Gilbert 收失组合估计失真，[Eryilmaz 等 §2 式 6](https://tahanimaturi.com/pdfs/importance-RESS.pdf#page=5)定义联合重要度，[WVTC §III-B/C](https://arxiv.org/html/2608.08698v1#S3.SS2)用即时信道信息调度。上述原文未见此固定份额下的双补判向实验。[GRACE §3](https://www.usenix.org/system/files/nsdi24-cheng.pdf#page=6)与[驱动](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace-gpu.py#L274-L288)采用置零，整包擦除为本协议扩展。[ResiComp 表 I](https://arxiv.org/html/2502.10812v1#S5.SS1.SSS4)与[代码](https://github.com/wsxtyrdd/ResiComp/blob/master/network/packet_tracer.py#L83-L109)支持 EP6 参数及先转移后输出。稳态消去式限于受控积分。

与 004 的成对共失、005 的可变宽度、009 的跨帧距离、021 的运动及残差反向倾斜区分。分支计数同比未必能均衡能量。保留分侧、相位、同输入拟合。对每个主包，交互量 I 为双补和无补达标位之和减两种单补达标位之和。两顺序平均差等于 (a+b) 乘两边首补增量差，加 b 乘两边交互量差。单列两种单补都失败而双补成功的格数及去交互后的判向分歧。另在只收 A 的联合质量按 CD 顺序加 0.01×(1,−1,−1,1)，只收 B 时反向，验证一、二元边际不变且达标差等于 0.01×(I_A−I_B)，仅作机制诊断。交互未改变可部署决定、直接对照追平或方向无法迁移均不能归功于双补。
