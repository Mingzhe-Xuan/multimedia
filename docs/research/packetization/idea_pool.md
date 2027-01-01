# 分包研究历史与去重

P2 与 P3 已通过，2027-01-01 开放登记。首轮视角不占用 Idea ID。先看[完整视频](experiments/p3-grace.md)、[图像](experiments/p3-kodak.md)、[包数与突发诊断](experiments/p3-diagnostics.md)及[信道初始化](experiments/p3-channel-audit.md)。提案和审核材料由主 Agent 统一登记，研究者只能在分配的策略目录内实现。

主 Agent 为每个独立假设分配一个永久 ID，检索问题、干预变量、机制和相关工作后再登记。修订沿用 ID。完成、否决及终止各计一次结案，每八个结案复盘一次。

共享诊断可查[开发集非零支撑与通道覆盖](experiments/support.md)。[002 的逐源反例](experiments/idea_002.md)显示活跃通道同包可以胜过错开，却未超过最强固定对照。后续方案还需与固定通道表、固定集中和分散对照区分。

| ID | 研究者及视角 | 机制、假设及反例 | 范围与基线 | 新颖性审核 | 动机审核 | 进度与证据 | 结案原因 |
|---|---|---|---|---|---|---|---|
| idea_001 | A1 可替代性 | 同位或邻位运动通道的有符号共失效应，若跨源不可复现则推翻 | GRACE IID20、30，14 项公共、同几何相位及无符号对照 | [PASS](reviews/idea_001-novelty.md) | [REJECT](reviews/idea_001-motivation.md) | [预登记](proposals/idea_001.md) · [648](experiments/idea_001.md) | 两侧交互相对效应 3.57% 和 0.67%，未到各 5%。同位越阈集中在单一背景 |
| idea_002 | D1 失真门槛 | 控制运动与残差活跃通道失分风险的重合，检验同分支边际下的联合分布 | GRACE IID30，IID10/20 对照，比较全局集中与分支集中 | [PASS](reviews/idea_002-novelty.md) | [REJECT](reviews/idea_002-motivation.md) | [预登记](proposals/idea_002.md) · [650](experiments/idea_002.md) | 同包相对错开的跨信道增量 1.867 pp，未到 2 pp。整源集中或均分仍有潜力 |
| idea_003 | C1 参考传播 | 参考漂移是否反转当前失真集中的收益，需用发送端可见历史预测 | GRACE IID30，固定内容布局和无历史对照 | [PASS](reviews/idea_003-novelty.md) | [REJECT](reviews/idea_003-motivation.md) | [预登记](proposals/idea_003.md) · [651](experiments/idea_003.md) | 中度损伤确会反转排序，但三位可见历史只有 +0.611 pp，未达 +2 pp |
| idea_004 | B1 网络相关 | 保持包内容固定，仅按共失越阈关系选择包编号 | GRACE EP6，平稳起点及等均值突发对照 | [PASS](reviews/idea_004-novelty.md) | [REJECT](reviews/idea_004-motivation.md) | [预登记](proposals/idea_004.md) · [649](experiments/idea_004.md) | 两类仅 32、25 对，各需 54。局部效应不足以支持该包序方案 |
| idea_005 | B2 突发长度与内容 | 在等可靠信道上联动活跃通道数、承载包数及相邻性，检验达标所需留存份数 | GRACE EP6，平稳与打乱位置对照，比较静态宽度、重要性单调排序和全部公共布局 | [PASS](reviews/idea_005-novelty.md) | [REJECT](reviews/idea_005-motivation.md) | [预登记](proposals/idea_005.md) · [653、659](experiments/idea_005.md) | 22 增到 44 只净增 23/1,800 帧，+1.278 pp 低于 +3 pp。44 与 66 的逐帧达标位相同 |
| idea_006 | A2 内容与连续送达 | 集中模式下用窗口内核心包连续送达概率作为达标参照，仅学习均分臂预测翻转 | GRACE IID30，IID10 对照，650 的 26 项固定及单帧、直接学习切换对照 | [PASS](reviews/idea_006-novelty.md) | [REJECT](reviews/idea_006-motivation.md) | [预登记](proposals/idea_006.md) · [664、667](experiments/idea_006.md) | 机制复现。部署方向比直接学习低 0.356 pp，原两布局事后选择至多胜扩展对照 3.378 pp |
| idea_007 | D2 局部运动损伤 | 控制各运动标量的边际损失，检验局部散失相对整区擦除的期望差是否可预测地异号 | IID30，固定全通道配额，比较局部能量、全失损伤与全分散等 | [PASS](reviews/idea_007-novelty.md) | [REJECT](reviews/idea_007-motivation.md) | [预登记](proposals/idea_007.md) · [665](experiments/idea_007.md) | 逐帧事后取最有利十区的 B 仅 −0.01852，未到 +0.05 |
| idea_008 | C2 频谱与参考传播 | 每个运动通道固定局部十包配额，考察等初始扰动下空间低频能量对两帧后残留的影响 | 原生 EP6，稳态与乱序复核，比较几何、无符号与即时失真选择 | [PASS](reviews/idea_008-novelty.md) | [REJECT](reviews/idea_008-motivation.md) | [预登记](proposals/idea_008.md) · [666](experiments/idea_008.md) | 初始扰动匹配仅 42/750，平滑份额差 0.000957 未到 0.03 |
| idea_009 | B3 突发跨帧相关 | 控制两帧重包的失守重合与集中强度，检验同一条参考链的共同受损是否更利于达标 | GRACE EP6，以平稳、独立重配、同幅度同侧和反向为对照 | [PASS](reviews/idea_009-novelty.md) | 668 同对翻转通过，待整窗回放 | [预登记](proposals/idea_009.md) | — |
| idea_010 | A3 失守后剩余运动覆盖 | 核心包失守后让局部仍有运动样本，检验同通道配额的棋盘和九包配对对后续过线的贡献 | IID30，全源整窗，比较同表置乱、全散、集中、移植与 006 自适应对照 | [PASS](reviews/idea_010-novelty.md) | 669 失守臂 | [预登记](proposals/idea_010.md) | — |
| idea_011 | D3 跨区域联合失守 | 相隔的运动和残差创新区域是否缺一不可，固定外围，控制两组的收失相关 | GRACE IID30，IID10 对照，比较原始能量、随机分区与 006 最强切换 | [PASS](reviews/idea_011-novelty.md) | 准备首关 | [预登记](proposals/idea_011.md) | — |
| idea_012 | C3 窗口内的风险次序 | 控制集中次数，利用均分达标概率衰减与集中成功率的相交点，窗首先定分散转集中时机 | IID30 全源，IID10 对照，反序、固定切点、两端和混合动作回归基线 | 待审 | 未进入 | [预登记](proposals/idea_012.md)，独审中 | — |

提案写入 `proposals/<ID>.md`，两项审核分别写入 `reviews/<ID>-novelty.md` 和 `reviews/<ID>-motivation.md`。记录冻结日期、对照环境、否定条件与实际意义。按[研究目标](goal.md)处理补充证据和补位。

[第一次复盘](conclusions/round-01.md)覆盖 001–008。后续比较需考虑完整窗口上限和直接学习的可部署对照。
