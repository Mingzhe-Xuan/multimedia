# 固定分支配额对照复核

**全矩阵元素随机多过线 1 帧，IID30 配额多过线 4 帧。** 本项为开发集固定对照，不计入研究提案。由[002 的 quota 臂](idea_002.md)原样迁移到[策略接口](../../../../packetization/strategies/idea_901/README.md)。每包固定运动与残差分支配额，分支内随机排列。配额只限定两个分支的总数。

按 25 源、3 轨迹与 15 帧计，每信道 1,125 帧。下表按含新对照的 15 项逐列重选最高达标率。全部为百分比。

| 条件 | 元素随机 | 分支配额 | 最高规则 | 最高达标率 |
|---|---:|---:|---|---:|
| iid10 | 86.133 | 85.956 | element_random | 86.133 |
| iid20 | 66.222 | 65.956 | element_random | 66.222 |
| iid30 | 44.800 | 45.156 | idea_901 | 45.156 |
| EP1 | 92.711 | 92.800 | idea_901 | 92.800 |
| EP2 | 94.489 | 94.756 | idea_901 | 94.756 |
| EP3 | 92.178 | 92.089 | element_random | 92.178 |
| EP4 | 71.822 | 71.111 | element_random | 71.822 |
| EP5 | 62.756 | 62.667 | element_random | 62.756 |
| EP6 | 34.756 | 35.289 | qlds | 36.178 |
| 九信道等权 | 71.763 | 71.753 | element_random | 71.763 |

配额平均 PSNR 37.290 dB，P05 为 30.097 dB，方差 15.542 dB²，SSIM 0.96319，估计源 BPP 0.104545。平均选择 13.471 ms，接收复原 14.343 ms。无额外选择字节，仍计每个逻辑包 16 字节保留字段。没有测量 LPIPS 或真实发送时延。

## 设备检查与复现

作业 654 仅在记录设备信息时因 NVML 版本不符而退出，依赖 655、656 没有运行。657、658 检查到 gq6000 的内核版本为 580.196.07，系统库为 580.196.11，冻结环境能够完成 GPU 运算。未修改系统、驱动或环境。[独立 Slurm 入口](../../../../packetization_studies/README.md)记录异常并检查 CUDA 计算，调用同一份冻结的 benchmark。命令见该入口与[离线复核](../../../../packetization_studies/offline/README.md)，将参数设为 `--strategy idea_901 --run-id quota`。

- 版本 `c71cf17907c7c7b362771309f51c4432475c0e4c`，冻结代码 `47475e938ac66bb7161b43f8300aa90833cb531d5e22cdf574e5e5f17da07cc1`，环境 `8b088902a552638d4b99c77327f0ee1e41f4921659eed69e9db74c6e80a00052`。
- GPU 作业 660 用时 319 秒，`runs/quota-660/complete.json` 的 SHA-256 为 `d2c03a44e7e32729b10e28fd2658f48db6731fae18a75a38e267a6745988ee38`。策略摘要 `b75fa32696fe1761ee16fec8bc2d7d1b14a4c9d15d2d6a3fc131175d09647839`。
- CPU 作业 661 使用 `analyze --runs vid-base-625 quota-660 --run-id quota-check` 审计 151,875 条。文件 `reports/quota-check-661/audit.tar.gz` 的 SHA-256 为 `ffd6f38ba4de55afabe564047cc80e92b24e5fe17dafb52c7dfb096f95065ba0`，内部矩阵为 `c4d9eceed34779d0f5308547ca2c921ddf69aeffc1acfadfd7ac90bcbc1be977`。
- CPU 作业 662 在 375 个布局与 2,250 次独立解码上复核 650 的 quota，含头部、掩码、码率、干净和受损 MSE 与达标位。IID10 与 IID30 各通过 967 和 508 帧。文件 `jobs/offline-quota-662.json` 的 SHA-256 为 `77d5f38064e347593de2304276503e8bbadb222bb9365bd7ad4e5d2740c5872d`。该版本的 pins 列出当时所有可用档案，实际只读取 650 和 660。
- SFTP 归档及文件校验通过。本地 `.packetlab/reports/quota-check-661/` 与 `.packetlab/reports/offline-quota-662.json`。
