# 006 独立新颖性审核

**PASS，2027-01-01。** 独立文献审核允许[预登记](../proposals/idea_006.md)进入固定对照诊断。贡献的边界是一个可证伪的预测。在冻结 GRACE 上，质量达标是否足够接近核心包连续送达，能否封存集中臂的逐帧结果，只训练分散臂预测，就确定两个完整布局的优劣。

| 可核先例 | 已有结论及区别 |
|---|---|
| [Wu 等，NOSSDAV 2003 §3.3.3，式 6–7](https://web.cs.wpi.edu/~claypool/papers/adapt-mpeg-fec/afec.pdf) | MPEG 帧硬依赖及 FEC 的可解码前缀已给出等比概率思想。五帧送达均值本身没有新颖性。GRACE 可以部分解码，核心送达和画质过线可能双向分离 |
| [Heng 等，ICASSP 2005 §§2–5](https://shiftleft.com/mirrors/www.hpl.hp.com/personal/John_Apostolopoulos/papers/EtoE_RDoptimized_MD_mode_selection_ICASSP05.pdf)、[Kim 和 Cho，ICME 2006 §3](https://www.cecs.uci.edu/~papers/icme06/pdfs/0000109.pdf) | 内容驱动的单描述、多描述选择及改冗余已有先例。006 的两个端点复用同一个编码与等容量布局，训练端只估计一侧 |
| [Zhang 等，JSAC 2000 §§III–IV](https://web.ece.ucsb.edu/publications/rose/pubs/pub36-JSAC6-00.pdf)、[Chakareski 等](https://web.stanford.edu/~bgirod/pdfs/ChakareskiMMSystems2005.pdf) | 丢失误差传播、期望失真优化已有研究。006 测的是过线事件，无接收端状态 |
| [GRACE §3 图 5](https://www.usenix.org/system/files/nsdi24-cheng.pdf#page=6) 与[作者评测实现](https://github.com/UChi-JCL/Grace/blob/master/grace-gpu.py#L611-L632) | 随机布局与部分恢复不能保证某一包的连续送达即代表成功，需要逐帧验证 |
| [Franc 等，JMLR §2.1 式 4](https://www.jmlr.org/papers/volume24/21-0048/21-0048.pdf#page=4) | 用近常数风险与预测风险比较属于已有决策方法。差异取决于跨源适用性及视频实验 |

**鉴别实验。** 每窗核对核心前缀 H、实际达标 Y 和理论概率 A 的差异，单列核心未全收仍达标、核心全收仍失败两类，并按刷新及帧位分层。除直接回归、单帧参照与能量对手外，增加从训练源估测集中臂均值和训练源调出的均分预测阈值，检验固定理论参照的贡献。1、3、5 帧前缀给出时间尺度复核。任何优于原有对照的可部署规则均须在最终比较披露。

650 的总体成绩曾用于形成假设，不能声称完全未见集中数据。可检验的是主决策参数仅依赖均分标签。先单独持久化每折标准化、拟合与分档，再打开两镜像的逐帧结果作对比。
