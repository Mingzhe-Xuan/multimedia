# 分包研究历史与去重

P2 与 P3 已通过，2027-01-01 开放登记。首轮视角不占用 Idea ID。先看[完整视频](experiments/p3-grace.md)、[图像](experiments/p3-kodak.md)、[包数与突发诊断](experiments/p3-diagnostics.md)及[信道初始化](experiments/p3-channel-audit.md)。提案和审核材料由主 Agent 统一登记，研究者只能在分配的策略目录内实现。

主 Agent 为每个独立假设分配一个永久 ID，检索问题、干预变量、机制和相关工作后再登记。修订沿用 ID。完成、否决及终止各计一次结案，每八个结案复盘一次。

共享诊断可查[开发集非零支撑与通道覆盖](experiments/support.md)。[002 的逐源反例](experiments/idea_002.md)显示活跃通道同包可以胜过错开，却未超过最强固定对照。后续方案还需与固定通道表、固定集中和分散对照区分。

| ID | 研究者及视角 | 机制、假设及反例 | 范围与基线 | 新颖性审核 | 动机审核 | 进度与证据 | 结案原因 |
|---|---|---|---|---|---|---|---|
| idea_001 | A1 可替代性 | 同位或邻位运动通道的有符号共失效应，若跨源不可复现则推翻 | GRACE IID20、30，14 项公共、同几何相位及无符号对照 | [PASS](reviews/idea_001-novelty.md) | [REJECT](reviews/idea_001-motivation.md) | [预登记](proposals/idea_001.md) · [648](experiments/idea_001.md) | 两侧交互相对效应 3.57% 和 0.67%，未到各 5%。同位越阈集中在单一背景 |
| idea_002 | D1 失真门槛 | 控制运动与残差活跃通道失分风险的重合，检验同分支边际下的联合分布 | GRACE IID30，IID10/20 对照，比较全局集中与分支集中 | [PASS](reviews/idea_002-novelty.md) | [REJECT](reviews/idea_002-motivation.md) | [预登记](proposals/idea_002.md) · [650](experiments/idea_002.md) | 同包相对错开的跨信道增量 1.867 pp，未到 2 pp。整源集中或均分仍有潜力 |
| idea_003 | C1 参考传播 | 参考漂移是否反转当前失真集中的收益，需用发送端可见历史预测 | GRACE IID30，固定内容布局和无历史对照 | [PASS](reviews/idea_003-novelty.md) | Slurm 651 测量中 | [预注册](proposals/idea_003.md) | — |
| idea_004 | B1 网络相关 | 保持包内容固定，仅按共失越阈关系选择包编号 | GRACE EP6，平稳起点及等均值突发对照 | [PASS](reviews/idea_004-novelty.md) | [REJECT](reviews/idea_004-motivation.md) | [预登记](proposals/idea_004.md) · [649](experiments/idea_004.md) | 两类仅 32、25 对，各需 54。局部效应不足以支持该包序方案 |
| idea_005 | B2 突发长度与内容 | 在等可靠信道上联动活跃通道数、承载包数及相邻性，检验达标所需留存份数 | GRACE EP6，平稳与打乱位置对照，比较静态宽度、重要性单调排序和全部公共布局 | [PASS](reviews/idea_005-novelty.md) | 准备 60 帧阈值检验 | [预登记](proposals/idea_005.md) | — |

提案写入 `proposals/<ID>.md`，两项审核分别写入 `reviews/<ID>-novelty.md` 和 `reviews/<ID>-motivation.md`。记录冻结日期、对照环境、否定条件与实际意义。按[研究目标](goal.md)处理补充证据和补位。
