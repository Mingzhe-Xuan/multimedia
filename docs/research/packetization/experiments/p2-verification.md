# 真实模型与评测复核

以[冻结协议](../benchmark.md)为准。环境清单见[上游版本、样本与权重](p1-environment.md)。作业 ID 均为 Guqq3 的 Slurm 记录。失败作业保留并计入资源占用。合成数据测试、原生检查、正式清单的端到端测试分别记录。

## 初步联调

| 作业 | 类型 | 结果与处理 |
|---|---|---|
| 584 | CPU 依赖 | 45 个附加包发布后离线安装，pip check、核心导入与当时的 137 项测试通过 |
| 585 | GPU 探针 | 614 秒后 Slurm 终止，外层脚本没有检测出信号状态，不作为成功证据 |
| 586、587 | CPU | 单独导入时缺失相对 models/other 目录，随后统一使用正式适配器的私有目录。138 个单元测试通过 |
| 588 | GPU 探针 | 61 秒后捕获首帧原生 BPG 调用栈，停止。前两次 GPU 探针共消耗 675 GPU 秒 |
| 589、590 | CPU | 未限额对照可见 192 个逻辑核，128×128 刷新块两次相同，1280×768 输入停滞。修复目录后的 139 项测试通过 |
| 591、592、593 | CPU | 各限 4 核和 2 核，两个作业各 6 秒，两个尺寸各重复两次，摘要一致。回归 140 项通过 |
| 594、595 | GPU 探针、CPU 回归 | 已通过首帧编码，原生零丢失重放与探针最大误差 0.00048828125，高于 1e-5，9 秒后失败。此时探针缺少正式推理设置。CPU 141 项通过 |
| 596、597、598 | GPU 探针、CPU 回归和权重 | 15 秒完成两档原生对照。144 项测试和 ResiComp 四片与全档校验通过 |

589 的固定输入为按 CHW 顺序从零递增的整数模 251，再除以 250。未限额的 128×128 刷新块长 2776 字节，SHA-256 为 `5c26274306fac31329c575254f030e3fbd430579d4a406eec10ae781a06dadf0`。这项对照只约束刷新块。大帧未限额时无成功结果，不能声称与未限额大帧字节一致。

[线程预算说明](../../../../packetization/slurm/README.md)记录应用范围。仅对旧版 x265 线程池的可见 CPU 数设上限，未改两份上游库或训练参数。对照需同时检查两档 CPU 分配、两次重复、刷新块历史摘要和大帧跨分配摘要。

591 和 592 的进程均仍可见 192 个核。只有 x265 的查询返回各自的 Slurm 额度。小图与 589 逐字节一致，大图均长 145455 字节，SHA-256 为 `5813caa64b637b5b7f6d400624318d04e7f3098e52e21532e4ac34ba1433fe3a`。

596 在 `7aab0a530645a533d298b3fa3c8655f9e1ee6267` 上使用相同的 `deterministic_inference()` 配置探针和主入口。上游原生重放与适配器都使用相同的数值设置，不改变容差。开发集 video-0 两档各核验 162 个参数张量，15 个 P 帧全收，前 5 帧 0% 和 20% 逐元素擦除，另独立重复原生操作。上述重建的最大绝对像素差均为 0。

| 模型 | 运动潜变量 | 残差潜变量 | CPU 相对 MSE 误差 | PSNR 误差，dB | SSIM 误差 |
|---|---|---|---:|---:|---:|
| 2048 | 128×48×80 | 96×48×80 | 1.15e-8 | 4.98e-8 | 2.15e-7 |
| 512 | 128×24×40 | 96×48×80 | 2.39e-8 | 1.04e-7 | 3.09e-7 |

## 验收条件

- 每种模型均需在正式清单上测试两种策略并发及独立重放。分析进程只能根据公开信息和收到的选择字段重建位置。
- GRACE 原生逐元素擦除为复现对照。全收检查全部 15 个 P 帧，首窗口检查 0% 与 20% 逐元素丢失，逐像素最大误差限 1e-5。
- ResiComp 检查原实现 QLDS 排序与上游全收、部分丢失、全丢的平均 PSNR 及估计 BPP。容差分别为 1e-3 dB 与 1e-5 BPP。公平基线的容量切分单列。
- 在原图与接收端输出上用独立 CPU 浮点实现复核 RGB MSE、PSNR 与 SSIM。相对 MSE 误差不超过 2e-5，PSNR 绝对误差不超过 1e-3 dB，SSIM 误差不超过 5e-4。
- 每次结果含完整性清单、源哈希、环境、版本、轨迹与逐帧记录。重复结果除计时字段外须完全一致。诊断与开发结果不计入验证集排名。

## ResiComp 正式清单

作业 599 和 600 在 2027-01-01 01:03:45 至 01:03:58（UTC+8）同时运行。使用同一快照、同一模型与同一张 `kodim01.png`，分别传入 `--strategy qlds` 和 `--strategy grid`。日志为 `jobs/benchmark-599.log` 与 `jobs/benchmark-600.log`，输出分别为 `runs/img-smoke-a-599` 与 `runs/img-smoke-b-600`。两项各含六种控制，分数不能视为开发集排名。

447 个参数张量已核验。原生 QLDS 顺序与适配器一致，原生包容量依次为 154、154、153、154、154、153、154、153、154、153。预设三种原生掩码的平均 PSNR 为 22.7042725881 dB，适配器误差 2.125e-7 dB。原生估计 0.4103695403 BPP，误差 0。独立 CPU 复算的相对 MSE 误差至多 4.58e-8，PSNR 绝对误差至多 1.99e-7 dB，SSIM 绝对误差至多 2.81e-6。

首次全规则重放 601 期间节点重启，记录文件为空，原作业步骤不存在。保留该次残档和 693 秒调度占用。换新作业号 602 后以相同版本和参数重跑，41 秒完成。603 对 599、600、602 做 CPU 复算。QLDS 和 Grid 重复记录除计时外逐字段一致。去重后 9 种布局各 6 行，共 54 行，解码失败 0。全收和全丢各一行，所有布局输出一致。

归档 `reports/img-check-603/audit.tar.gz` 为 7783 字节，SHA-256 为 `ede25c44f28a5a0dcf362895bcccf459ad81a0ac6337dc1aceaed18e01445705`。SFTP 取回后先核对归档，再复核内部 `matrix.npz` 的 SHA-256 为 `2d474d96d6bd4af99bff1b25406ba7de1eb3838af32db0a0c5e3e3ad99bf6043`。环境、模型、输入与源代码摘要及各次运行完整性清单摘要见同档 `results.json`。

## 冻结版双平台验收

来源修复后的 Git 提交为 `0f4d0cc8e6d7cd277d63e9848e174ab3dbd3f02b`，评测模块摘要为 `47475e938ac66bb7161b43f8300aa90833cb531d5e22cdf574e5e5f17da07cc1`。615 在服务器通过 146 项测试，无跳过。测试执行 `python -m pytest -q packetization/tests`，本地同样通过 146 项。下表时间为 2027-01-01，UTC+8。

| 平台 | 双策略并发 | 公共重放 | CPU 复算 |
|---|---|---|---|
| ResiComp | 617 QLDS、618 Grid，01:29:05 同时起跑，重叠 17 秒 | 619 复测 9 项 × 6 种控制 | 620 验证 54 个唯一项目，9 个策略的非计时字段摘要还与修复前 603 一致 |
| GRACE 2048 | 621 element_random、622 QLDS，01:30:40 同时起跑，重叠 15 秒 | 623 复测 14 项 × 6 种控制 × 15 帧 | 624 验证 1260 个唯一项目 |

两端都仅使用开发集首个来源。控制包括全收、全丢、首包丢失、连续丢失、IID 20% 和 EP4。每个作业由 Slurm 独立取 Git 快照并写入 `runs/运行名-作业号`。同名策略在单独运行与组合重跑之间只允许耗时不同。日志和轨迹保存在同一任务根目录。重放命令如下。

```bash
export PACKET_ROOT=/data/xmz/packetization
bash packetization/slurm/submit.sh --codec resicomp --strategy qlds --mode smoke --run-id img-ref-a
bash packetization/slurm/submit.sh --codec resicomp --strategy grid --mode smoke --run-id img-ref-b
# 两项结束后提交公共重放
bash packetization/slurm/submit.sh --codec resicomp --strategy public --mode smoke --run-id img-ref-public
# 重放完成后用实际作业号替换以下示例
bash packetization/slurm/submit.sh analyze --runs img-ref-a-617 img-ref-b-618 img-ref-public-619 --run-id img-final

bash packetization/slurm/submit.sh --strategy element_random --mode smoke --run-id vid-smoke-a
bash packetization/slurm/submit.sh --strategy qlds --mode smoke --run-id vid-smoke-b
# 两项结束后提交公共重放
bash packetization/slurm/submit.sh --strategy public --mode smoke --run-id vid-smoke-public
# 重放完成后用实际作业号替换以下示例
bash packetization/slurm/submit.sh analyze --runs vid-smoke-a-621 vid-smoke-b-622 vid-smoke-public-623 --run-id vid-check
```

三个 GRACE 作业在所有 15 个 P 帧的无损掩码测试和前 5 个 P 帧的原生 0% 与 20% 控制上最大像素差均为 0。CPU 独立复核中，全收和受损两种样本的最大相对 MSE 误差为 6.81e-8 以内，最大绝对 PSNR 误差在 2.96e-7 dB 以内，最大绝对 SSIM 误差在 2.66e-7 以内。两平台解码失败数均为 0，重复布局的逐项非计时字段全部相同。

| 服务器归档 | SHA-256 | 内部 matrix.npz 的 SHA-256 |
|---|---|---|
| `reports/img-final-620/audit.tar.gz` | `e660bb001b0ec0ff8ce189142b46c6158beab7fd232d1f98b9267d9483a17010` | `ca4581969e07686b146bf804730f0f8213996ffde45e28925a78bf592997a2dc` |
| `reports/vid-check-624/audit.tar.gz` | `79b050c8033fc3d4bcbc309a36b065b3dcb5bf8b1a8f5be2196fe16d6f655b54` | `850955ba59f2ce7f60b54d3b1f7aa3667e04d93611e507ba96aec1c3a98f2dac` |

两份归档均经 SFTP 取回并核验整档和内部矩阵。独立 CPU 复算会校验输入、逐行轨迹、选择字段、接收方分组、干净重建、计分及重复性。逐帧数值表留在服务器，归档提供可交叉核查的紧凑矩阵。主实验使用逻辑包和原生估计 BPP，尚无真实传输字节或时延结论。

## 覆盖与资源

- [网络测试](../../../../packetization/tests/test_network.py)按 6 种 EP、5 个种子、每种 1100 个连续事件与上游逐位核对。IID、EP、平稳两状态共 11 个条件各用 20 万个事件核验丢包率与连续长度。另有[有限长度和起点检查](../../../../packetization/tests/test_horizon.py)。
- [分组与逆映射](../../../../packetization/tests/test_layout.py)和[策略加载](../../../../packetization/tests/test_plugin.py)覆盖非法输入、非整除几何、全收、全丢、选择字段丢失、除法余数和独立进程重建。[执行与复算](../../../../packetization/tests/test_runner.py)覆盖失败帧保留、参考链重置、篡改、换序和测试锁。
- P1 至 P2 的 GPU 作业按 Slurm 分配时间计。585、588、594、596、599、600、601、602、617、618、619、621、622、623 依次为 614、61、9、15、16、13、693、41、18、17、26、15、15、45 秒，共 1598 GPU 秒，约 0.444 GPU 小时。包括失败和节点重启后失效的分配。
- 冻结后补充 28 项小规模穷举测试，本地共 174 项通过。14 种规则对 6 个元素分别装入 4 包和 6 包，穷举全部 16 和 64 种收包组合，逐位置核对缺失与恢复。评测模块摘要不变。
