# Muse Video-MME Short 复现结果（单种子）

2026-12-09 完成两种模型各 300 个视频、900 道原题的正式评测，仅运行 seed 0。结果已通过服务器逐题审计、SFTP 整包及成员 SHA-256 校验，并按原始标注在本机独立复算。两种模型均低于原文 Short 参考成绩；按用户要求，本轮复现收工，差异归因和分析实验留待后续。

本次为依据论文的独立重建，未使用作者官方实现。正式运行使用 `mode=eval`、对应模型 LongVideoBench validation 全部 1,337 题的路由校准及 cue 协议 2；强制检索校准的成绩不进入本表。[实现与协议](README.md) · [Muse 原文 Table 2](https://arxiv.org/html/2612.01295v1#S3.SS2)

| 模型 | 正确数 / 原题数 | 本次准确率 | 原文准确率 | 与原文差值 |
| --- | ---: | ---: | ---: | ---: |
| Qwen2-VL-7B-Instruct | 594 / 900 | 66.00% | 70.7% | −4.70 个百分点 |
| VideoLLaMA3-7B | 605 / 900 | 67.22% | 72.7% | −5.48 个百分点 |

原文报告三次重复均值，本次为单种子结果。当前证据支持这两组重建运行的实际成绩，尚不足以解释与论文的差距。

## 时延与有效性计数

本次所有模型前向均在服务器的 NVIDIA RTX PRO 6000 Blackwell Workstation Edition 上执行，使用模拟的 8 Mb/s 上下行，帧通信按原始 RGB 载荷计费。原文使用 Jetson TX2 NX/A40；设备计算、传输编码及部署口径存在差异，因此以下时延不能作为同硬件复测。[原文实验设置](https://arxiv.org/html/2612.01295v1#S3.SS1) · [环境记录](../../../agents/env.md)

| 模型 | 原文时延 (s) | 本次查询时延，含模拟链路 (s) | 本次查询运行时间 (s) | 每题平均帧上传 (B) |
| --- | ---: | ---: | ---: | ---: |
| Qwen2-VL-7B-Instruct | 8.3 | 27.977 | 0.943 | 27,492,485 |
| VideoLLaMA3-7B | 6.2 | 23.330 | 0.683 | 22,833,799 |

| 模型 | 无效选项 | 触发检索题数 | cue 回退题数 | warm-up 帧数 | cue 引导帧数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2-VL-7B-Instruct | 0 | 667 | 10 | 706 | 9,433 |
| VideoLLaMA3-7B | 0 | 541 | 10 | 543 | 7,939 |

请求解析失败时显式回退到原问题，原始输出和回退标记均保留。用于正式评测的 LVB 校准中，Qwen 有 13/1,337 次回退，VideoLLaMA3 有 119/1,337 次回退；人工检查的 VideoLLaMA3 样例包含嵌套 JSON 被拒绝的情况。协议验收不证明每次请求的语义有效性。

背景云记忆累积压缩场景 token，补充帧 token 用于本题解码后释放；端侧帧库和背景记忆在同视频问题间保留。跨查询保留补充帧的规则属于公开描述未明确的重建选择，详见 [README](README.md)。

## 产物与核验

评测源码冻结在 `b6d5b64649826f91b8342cfa3c2a8f40ccb6d5ba`。两组正式 GPU 数组为 174 / 179，CPU 逐题审计为 175 / 183，最终导出为 184。服务器收尾检查确认任务队列为空、受控源码干净、1080 回环监听已释放。

原始结果包包含两模型正式逐题结果、四组完整校准、原始标注、逐组审计及实际核验程序。2,770 个成员各有 SHA-256，另含导出 manifest。以下链接指向本机产物，原始生成物不随普通 Git 提交：

- [本机结果包](cache/muse-short-v2-b6d5b64-complete.tar.gz)
- [原题与逐组审计](cache/muse-short-v2-b6d5b64-complete/results/short-results-audit.json)
- [完整导出清单](cache/muse-short-v2-b6d5b64-complete/export-manifest.json)

服务器结果包：`/data/xmz/muse_reproduction/results/exports/muse-short-v2-b6d5b64-complete.tar.gz`。

整包 SHA-256：`61c033576f2d13c4e44e02148746f494cfd7e37a5b243c0f172379528f62de5c`。

逐组审计 SHA-256：`7e634e2cbb74dc1ba84d5cf248a536aa50d62de92b0da33ba6e663069ce65224`。
