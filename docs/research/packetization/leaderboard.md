# 分包研究进展与排名

| 阶段 | 状态 | 证据 |
|---|---|---|
| P0 | 执行协议 v1 | [预先固定的主指标、切分和预算](benchmark.md) |
| P1 | 通过 | [环境与实物清单](experiments/p1-environment.md)、[上游版本与复用依据](literature.md)、[评测入口](../../../packetization/README.md) |
| P2 | 通过 | [0f4d0cc 双模型验收](experiments/p2-verification.md)，54 项图像和 1260 项视频控制记录，重复结果一致 |
| P3 | 通过 | [25 个视频和 14 项公共基线](experiments/p3-grace.md)、[图像基线](experiments/p3-kodak.md)、[包数和码率](experiments/p3-diagnostics.md)、[信道初态](experiments/p3-channel-audit.md) |
| P4–P6 | 并行探索 | [提案和独立审核索引](idea_pool.md)、[分支配额对照及设备复核](experiments/quota.md) |
| P7–P8 | 未启动 | 等待验证集筛选和单一候选锁定 |

仅列经校验的验证集结果。开发集诊断、单元测试及 Oracle 不参加排名。不同协议版本或验收范围分表。
