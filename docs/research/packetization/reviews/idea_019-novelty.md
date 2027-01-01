# 019 独立新颖性审核

**PASS**，2027-01-01，独立审核人 nov019。仅允许[开发动机诊断](../proposals/idea_019.md)。

[Liang 等 2003 式 1](https://web.stanford.edu/~bgirod/pdfs/Liang_ICASSP03.pdf#page=2)及[扩展工作式 8、图 4–5](https://web.stanford.edu/~bgirod/pdfs/LiangCSVT2008.pdf#page=9)讨论跨帧正负相关、重叠损伤及低运动序列。[Distortion Chains 式 2–3](https://web.stanford.edu/~bgirod/pdfs/Chakareski_ICASSP04.pdf#page=2)直接测条件失真。[Charikar §3](https://www.cs.princeton.edu/courses/archive/spring04/cos598B/bib/CharikarEstim.pdf#page=4)给出投影与夹角的概率关系。[Semantic-Aware NVC §II](https://arxiv.org/html/2609.16279v1#S2)同样采用 4×4 空间分区。这里让前帧已发头中七位局部方向预报集中区域，在无收失反馈、固定运动掩码和各标量相同 IID 边际下，检验是否有真实跨帧剩余效应。

[残差合成](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/subnet/synthesis.py#L8-L35)有逆归一化，潜变量符号和输出方向未必一致。保持 A1 同位对错位、A2 真实与全收分支。补相同投影处理绝对值的同预算观测，以控制非零支撑持续。若合成器为仿射且完整积分，平均交叉优势应为零。仅强制主包两状态会受外围有限样本不平衡影响。A3 等边际掩码仍不等同 IID。864 对只有 12 个独立开发源。头的历史分量只给发送端选区，收端只凭当前头恢复位置，完整 160 字节逐帧计费。
