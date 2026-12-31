# P3 GRACE 开发集公共基线与选择空间

按[协议 v1](../benchmark.md)，25 个视频、9 个信道、3 次重复、15 帧、14 个布局。Slurm 625 得到 141750 行，636 独立重放及 645 八组矩阵交叉核查全部通过。使用 2048 模型、10 个数据包及单独的 I 刷新事件，仅比较逻辑容量。

**element_random** 达标 7266/10125，得分 71.763%。按信道留一视频选择为 71.862%。按信道、源、源与信道、整条轨迹和 5 帧独立窗口事后选取的结果依次为 71.921%、72.672%、73.748%、74.923%、76.632%。

按信道事后选择仅提高 0.158 个百分点，按整条轨迹选择提高 3.160 个百分点。即使每 5 帧事后重新选择，已有规则也只达到 76.632%，净增 493 帧，比 507 帧少 14 帧。对完整开发矩阵，单纯在每个窗口挑一个现有方法达不到目标。这个结论未排除新布局、窗口内的因果自适应或预先登记的特定场景。

| 方法 | 达标率 % |
|---|---:|
| element_random | 71.763 |
| qlds | 69.630 |
| grid | 69.314 |
| random | 68.178 |
| fixed_random | 67.595 |
| cross_channel | 65.067 |
| flat_interleave | 63.230 |
| row | 57.442 |
| row_groups | 55.990 |
| channel_interleave | 51.407 |
| flat_block | 50.746 |
| block | 37.837 |
| hilbert | 37.373 |
| raster | 36.978 |

[独立复核](../../../../packetization_studies/README.md)的来源分层表及配对计数可从 `/data/xmz/packetization/jobs/strata-645.json` 复查。SHA-256 为 `d1b919a8e4842bcd867627dd32adf01e195308f503782ca0bce17dd9c6fd43cd`。主矩阵含逐帧达标、MSE、事件掩码及指标，位于 `/data/xmz/packetization/reports/vid-main-636/audit.tar.gz`，SHA-256 为 `5e68449a89a661e626f6069302ce8923ec808577304ad3cbc5eccd8b072d1558`。这是服务器端复核结果，本地副本待 SFTP 核验后展开。更多见[图像](p3-kodak.md)、[码率与包数诊断](p3-diagnostics.md)、[信道初态核验](p3-channel-audit.md)。
