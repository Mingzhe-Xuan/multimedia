# 017 独立新颖性审核

**PASS**，2027-01-01，独立审核人 nov017。仅允许[开发动机诊断](../proposals/idea_017.md)。

[Kim 与 Lee 的 MDMC 摘要](https://pure.korea.ac.kr/en/publications/multiple-description-motion-coding-algorithm-for-robust-video-tra-2/)涉及两份运动分解和单收预测。[Lama 与 Kwon §II–III](https://oak.go.kr/central/journallist/journaldetail.do?article_seq=12826)和 [Belfor 等 §III–IV](https://repository.tudelft.nl/file/File_5c2b8709-6acc-4d8c-9f9b-d5d5c1d5e279#page=3)已研究正交、棋盘和按内容选格。[Huang 与 Wu 式 12–16](https://arxiv.org/pdf/cs/0609123#page=8)有质心误差与离散度的分解。017 固定同点通道对，检验[合成器非线性](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/subnet/synthesis_mv.py#L8-L57)能否使互补单收的共同偏差随空间相位改变。013 改同点配对，015 的 P2 仅与 Z 主体相似。

原两条整窗机会界均成立。再用相同表算更紧的界。把每窗最优相位的达标数减某固定相位的达标数，每项非负。扩大到全部窗口后再取三种差的最小值仍是上界。即所有窗口的最大值之和减去最强单相位总数，净差需至少 57 帧。该对照共享候选启用决定。若继续，检验仿射零效应、等权中点和分歧、直接学习单收及完整递推。机会不足只能否决三相位选择，不能推出位移读数或非线性为零。
