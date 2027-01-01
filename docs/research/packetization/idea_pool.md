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
| idea_009 | B3 突发跨帧相关 | 控制两帧重包的失守重合与集中强度，检验同一条参考链的共同受损是否更利于达标 | GRACE EP6，以平稳、独立重配、同幅度同侧和反向为对照 | [PASS](reviews/idea_009-novelty.md) | [REJECT](reviews/idea_009-motivation.md) | [预登记](proposals/idea_009.md) · [668、670、674](experiments/idea_009.md) | 半集中在 75 窗从未入选，506 帧低于前缀选择的 515。事后机会也只有 +4.267 pp |
| idea_010 | A3 失守后剩余运动覆盖 | 核心包失守后让局部仍有运动样本，检验同通道配额的棋盘和九包配对对后续过线的贡献 | IID30，全源整窗，比较同表置乱、全散、集中、移植与 006 自适应对照 | [PASS](reviews/idea_010-novelty.md) | [REJECT](reviews/idea_010-motivation.md) | [预登记](proposals/idea_010.md) · [669、671、676](experiments/idea_010.md) | 恢复现象成立。完整逐窗上界 655 对 620，最多 +3.111 pp |
| idea_011 | D3 跨区域联合失守 | 相隔的运动和残差创新区域是否缺一不可，固定外围，控制两组的收失相关 | GRACE IID30，IID10 对照，比较原始能量、随机分区与 006 最强切换 | [PASS](reviews/idea_011-novelty.md) | [REJECT](reviews/idea_011-motivation.md) | [预登记](proposals/idea_011.md) · [673](experiments/idea_011.md) | 同包有利，但去中位数评分比直接能量差 0.467 pp |
| idea_012 | C3 窗口内的风险次序 | 控制集中次数，利用均分达标概率衰减与集中成功率的相交点，窗首先定分散转集中时机 | IID30 全源，IID10 对照，反序、固定切点、两端和混合动作回归基线 | [PASS](reviews/idea_012-novelty.md) | [REJECT](reviews/idea_012-motivation.md) | [预登记](proposals/idea_012.md) · [672](experiments/idea_012.md) | 仅 13/75 窗选择内点，预测 +0.134 pp。未触发真实路径干预 |
| idea_013 | C4 运动解码的方向支撑 | 固定逐点标签和各运动通道配额，按冻结合成器的二维位移响应调整连续擦除后能共同存活的通道 | 原生 EP6，连续与间隔擦除、同能量和同槽布局、两端和分区选择 | [PASS](reviews/idea_013-novelty.md) | [REJECT](reviews/idea_013-motivation.md) | [预登记](proposals/idea_013.md) · [677](experiments/idea_013.md) | 端点偏差升 3.46%，75 个锚点均与原始能量同选 |
| idea_014 | D4 低时间活动和误差抵消 | 运动补偿和校正残差损伤若反向，保留同一空间位置的双支联合收失可能胜过错位擦除 | IID30 按 P3 时间活动低半源，另半及 IID10 对照。固定相位、能量和同特征达标拟合 | [PASS](reviews/idea_014-novelty.md) | [REJECT](reviews/idea_014-motivation.md) | [预登记](proposals/idea_014.md) · [679](experiments/idea_014.md) | 低组 109/216 内积为负，无一次胜较好单失，合计 −0.583 pp |
| idea_015 | B4 突发时的同通道邻居 | 每个运动通道六等份，固定承载和每份损失边际，利用时间相关让同一奇偶子格有更高概率完整送达 | 原生 EP5，稳态与 IID20，比较交叉位置、打散、网格、两端切换 | [PASS](reviews/idea_015-novelty.md) | [REJECT](reviews/idea_015-motivation.md) | [预登记](proposals/idea_015.md) · [678](experiments/idea_015.md) | 75 个起点同半三失平均 MSE 都较低，仅 8 个达标有差。稳态 +0.849 pp 未到 1.50 |
| idea_016 | A4 两支擦除的方差 | 同一外围下分别操纵两支集中或均摊，检验损伤尾部及后继效应能否指导逐帧重选 | IID20 全源，IID10/30 及 EP5 机制对照。含 010 U、固定四臂与直接选择 | [PASS](reviews/idea_016-novelty.md) | [REJECT](reviews/idea_016-motivation.md) | [预登记](proposals/idea_016.md) · [680、691、696](experiments/idea_016.md) | 七项机会检查通过，真实 IID20 为 776 对 844，−6.044 pp。准入消融同选 |
| idea_017 | C5 运动解码共同偏差 | 互补运动布局分别单收时平均位移偏差和分歧可分开检验，评估合成非线性是否能解释差异 | 原生 EP6 全源，稳态与 IID30 对照，纳入 009 与固定、同特征选择 | [PASS](reviews/idea_017-novelty.md) | [REJECT](reviews/idea_017-motivation.md) | [预登记](proposals/idea_017.md) · [681](experiments/idea_017.md) | 最优整窗联合界 571 对 515。相位自适应相对固定 Z 最多增加 4 帧 |
| idea_018 | B5 刷新区 P 分支替代 | 刷新信息与同一区域 P 数据能否互补，控制第十一位与边缘槽相关，检验交换两区域的作用 | EP6 低时间活动源，反向、棋盘、错位、切断刷新相关性与两端选择 | [PASS](reviews/idea_018-novelty.md) | [REJECT](reviews/idea_018-motivation.md) | [预登记](proposals/idea_018.md) · [689](experiments/idea_018.md) | 平稳 F−R 仅 +0.330 pp，较棋盘低 1.201 pp。仅当次刷新作用明显 |
| idea_019 | D5 相邻校正残差 | 只用上一帧已发头的分区符号，检验连续校正叠加或抵消能否指导当前残差集中程度 | IID30 低时间活动，保持运动掩码。反向、错位、全聚全散、同信息拟合 | [PASS](reviews/idea_019-novelty.md) | [REJECT](reviews/idea_019-motivation.md) | [预登记](proposals/idea_019.md) · [690](experiments/idea_019.md) | 同位净判向 10/864，低于错位 25 和无符号 53。达标交互 −0.370 pp |
| idea_020 | C6 三阶共失 | 将九组等概率置换为 4/4/1 或 5/2/2，保持二阶效应相同，检验高阶同时擦除与参考累积是否改变整窗过线 | IID30 全源，对照 IID10/20、006 双方向、同均值方差、等份和直接拟合 | [PASS](reviews/idea_020-novelty.md) | [REJECT](reviews/idea_020-motivation.md) | [预登记](proposals/idea_020.md) · [697](experiments/idea_020.md) | 八选一事后上限 739。实际只启用 6 窗，形状机会 1 帧低于 57，完美判向至多 590 对 620 |
| idea_021 | B6 单端送达时两支互补 | 两端反向倾斜运动和残差份额，让相邻补包补短缺分支。以反向、无偏、独立边缘复核补足效果 | EP6 低时间活动整源。对照公共、006、009、017 与同输入三选 | [PASS](reviews/idea_021-novelty.md) | [REJECT](reviews/idea_021-motivation.md) | [预登记](proposals/idea_021.md) · [700、701](experiments/idea_021.md) | 对反向 +2.956 pp，对均匀 −0.956 pp、半偏 −0.820 pp。伪角色方向差更大 |
| idea_022 | D6 参考误差的传递 | 当前 MV 擦除会改变双线性取样网格。按名义零位移的插值权重配对区域，固定其他数据，对照反向和传入误差 | IID30 低时间活动，含参考干净和受损的配对反事实、全聚全散和既有强对照 | [PASS](reviews/idea_022-novelty.md) | [REJECT](reviews/idea_022-motivation.md) | [预登记](proposals/idea_022.md) · [702](experiments/idea_022.md) | 插值方向成立。最终输出中旧误差只降 0.527%，达标双差 −8/432，需 +9 |
| idea_023 | A5 残差通道的后继损伤 | 以冻结残差合成器脉冲响应估计通道损伤持续性，当前同强度时集中衰减快的通道 | 原生 EP6 全源，对照反向、瞬时能量、009、017 和同信息预测 | [PASS](reviews/idea_023-novelty.md) | [REJECT](reviews/idea_023-motivation.md) | [预登记](proposals/idea_023.md) · [703](experiments/idea_023.md) | 60/375 帧可匹配，无一达到预测差 0.05。相对 2×2 平滑至多改变 18 帧次 |
| idea_024 | C7 上一动作留下的参考余量 | 前帧同过线能否反转下一动作偏好。固定真实前缀、事件与后缀，对两次相邻聚散动作作双差 | IID30 全源，含 006 两向、32 个固定日程、无结构与全交互决策 | [PASS](reviews/idea_024-novelty.md) | [REJECT](reviews/idea_024-motivation.md) | [预登记](proposals/idea_024.md) · [706、708、712](experiments/idea_024.md) | 主法 631 对当帧对照 660，−2.578 pp。双达标交互为正但严格偏好反转为零 |
| idea_025 | B7 同侧双补与阈值 | 两主包及两个补量身份不变，判定哪一侧单收时需要两补才能过线。两支同率 | EP6 全源，固定方向、分侧、两端、镜像、相同特征直接拟合 | [PASS](reviews/idea_025-novelty.md) | [REJECT](reviews/idea_025-motivation.md) | [预登记](proposals/idea_025.md) · [709、710](experiments/idea_025.md) | 主序有利的 11 窗全部漏掉，改向 8 窗中 7 窗无差。双序留源均 −0.155 pp |
| idea_026 | D7 残差合成器的增益变化 | 失去一份能否通过逆归一化放大其余份的校正误差。对比真实和固定增益的受控解码 | IID30 低时间活动源，三等份、真实单失强度、固定增益和直接拟合 | [PASS](reviews/idea_026-novelty.md) | [REJECT](reviews/idea_026-motivation.md) | [预登记](proposals/idea_026.md) · [713、730](experiments/idea_026.md) | 共同偏差降 2.652% 未达 3%，三臂均 304/324，净增 0 |
| idea_027 | A6 运动网格的同步形变 | 固定区内模式，分区循环重标三包，分摊最坏面积形变。区别于 017/026 | 高时间活动源 IID30，固定、端点、能量与同信息拟合 | [PASS](reviews/idea_027-novelty.md) | [REJECT](reviews/idea_027-motivation.md) | [预登记](proposals/idea_027.md) · [731](experiments/idea_027.md) | 实际最坏形变降 1.91% 未达 10%，195/585，比最强少 75 帧 |
| idea_028 | B8 两支的最低可接受收量 | 枚举运动和残差各四份在三个槽的组合，比较完整二维达标边界与线性、矩形近似 | EP6 全源，同率、分支聚散、强直接预测和位置对照 | [PASS](reviews/idea_028-novelty.md) | [REJECT](reviews/idea_028-motivation.md) | [预登记](proposals/idea_028.md) · [733、741](experiments/idea_028.md) | 双反序 −0.014 pp，无源胜。75 窗全动作最优与 I 相同。折外低 4.601 pp |
| idea_029 | C8 用校正残差估计纹理运动敏感度 | 假想三包损失的位移沿残差纹理双向采样，比较转向、错位与旋转平均 | IID30 全源，保持 024 两动作，竞争当帧最强对照和同信息直接拟合 | [PASS](reviews/idea_029-novelty.md) | 开发干预中 | [预登记](proposals/idea_029.md) | — |
| idea_030 | D8 未观测的历史损伤分布 | 同均值时首帧配额是否反转次帧最优份数。联合递推累计损伤与信道状态 | EP5 全源，两帧受控反转、均值、过线、无记忆、同信息直接预测 | [PASS](reviews/idea_030-novelty.md) | 开发干预中 | [预登记](proposals/idea_030.md) | — |
| idea_031 | A7 零填充的自然码字混淆 | 匹配同帧自然运动四元组，阻断部分删失与部分保留同时发生 | IID30 低活动组，锁定 024 门控，比较频数置换、支撑和全零代价 | [PASS](reviews/idea_031-novelty.md) | 开发干预中 | [预登记](proposals/idea_031.md) | — |

提案写入 `proposals/<ID>.md`，两项审核分别写入 `reviews/<ID>-novelty.md` 和 `reviews/<ID>-motivation.md`。记录冻结日期、对照环境、否定条件与实际意义。按[研究目标](goal.md)处理补充证据和补位。

[第一次复盘](conclusions/round-01.md)覆盖 001–008。后续比较需考虑完整窗口上限和直接学习的可部署对照。

[第二次复盘](conclusions/round-02.md)覆盖 009–015 和 017。每个新增布局先核对整窗机会、真正的决策分歧和同信息对照。

[第三次复盘](conclusions/round-03.md)覆盖 016、018–023、025。区分有机会、发生真实分歧和能在新视频上选对方向，后续纳入当前最强同场对照。

未另立项的近似提案保留供对照。D6 提出把三组各分两半，四承载包采用星形或三角关系，在随机翻转半区后保持二元边际，集中检验三组同时失守。与 020 的高阶共失动机重叠，作为候选几何对照，不计结案。

B7 曾考虑跨帧的轻重两份方向。忽略刷新且升档作用单调时，换方向相对所有同决定固定朝向的均值，即使持续到窗末也仅约 3.38 pp。该近似不构成原信道上界，保留为机制反例。025 改查同帧双补量的选择。
