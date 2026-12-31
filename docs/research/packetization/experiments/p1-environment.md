# 分包评估环境与实物清单

## 复用位置

本项目复用 [GRACE 提交 14f1721](https://github.com/UChi-JCL/Grace/tree/14f1721663acd5d16ca776ce61b4a5860167d24d) 的 GPU 驱动、运动和残差表示、BPG 刷新块及解码器。图像端采用 [ResiComp 提交 4db1d6e](https://github.com/wsxtyrdd/ResiComp/tree/4db1d6ef7f429a7e06c5e506f961b8fd015800fa) 的量化、IntraSlice 包内熵估计、掩码恢复和合成网络。用户提供的策略只返回当前布局和公共选择字段。详见[策略约定](../../../../packetization/strategies/README.md)。

Guqq3 的独立任务目录为 `/data/xmz/packetization`，下文以 `$PACKET_ROOT` 指代。源码从 `codex/packetization` 分支同步，在每个 Slurm 作业启动时按提交 ID 建立临时快照。上游仓库保存在 `third_party/{Grace,ResiComp}`。两者不随本项目重新分发。工作树的上游版本和跟踪文件差异在加载权重前检查。

## 数据与权重

摘要对应本机完整文件。传输按[资产入口](../../../../packetization/datasets/README.md)执行。只有服务器逐件校验成功后才可运行相应评测。

| 资源 | 字节数 | SHA-256 |
|---|---:|---|
| [GRACE 模型原包](https://drive.google.com/file/d/1IWD-VUc0RPXXhBzoH5j9YD6bl8kzYYJ1/view) | 521768960 | `fc791bec606b0e0925c0bacb264f9c328c32f9f0b7d292d6410fe002f70b269d` |
| GRACE 512、2048 与 SpyNet 的选取归档 | 43970560 | `40a702b873c2077af91c3f80a8924941ddf2923190b02aeafe462d504975354a` |
| [官方 GraceVideos.zip](https://drive.google.com/file/d/1iQhTfb7Kew_z97kDVoj2vOmQqaNjBK9J/view) | 285439852 | `31878c9ee6f51ed574ccc16354ccfe7f6c88b9b4acf379a35ec87dccc4d0586a` |
| 官方 video-0.mp4 单独联调副本 | 3537638 | `e942bbeb3f77e111d7c1f27ca8183bc7baae1dbf023db2eb8fd09dacc42addcc` |
| [ResiComp 0.1 / 0.0017](https://drive.google.com/file/d/1jzUYdJwarZEM6vTTNiQoI3Uk4NDM7eZk/view) | 523472591 | `2bc169585d4a6a3478392987a29e0ffbd4c18da13b86a16959f016b12cb9e05a` |
| [Kodak 原始 24 图](https://r0k.us/graphics/kodak/) 本机归档 | 15441920 | `86015e9a3d1acde6aa8677666ca69db5933dff7356fe9f9ffc03afa172fdc2d3` |
| [CLIC Professional Valid 2020](https://data.vision.ee.ethz.ch/cvl/clic/professional_valid_2020.zip) | 134834429 | `00be38092ade2ab5163b65f7f6523d46c7bca147007f559adbb02c0afc236b7d` |
| [SqueezeNet 1.1](https://download.pytorch.org/models/squeezenet1_1-b8a52dc0.pth) | 4958839 | `b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b` |

598 已逐段和整体校验 ResiComp 权重，604 校验 CLIC Professional Valid 2020 的 41 张图像。服务器端 LPIPS 的 SqueezeNet 1.1 主干摘要与表中相同，lpips 0.1.4 自带的 `weights/v0.1/squeeze.pth` 标定文件 SHA-256 为 `4a5350f23600cb79923ce65bb07cbf57dca461329894153e05a1346bd531cf76`。

原始视频归档只取 `testvideos/video-0.mp4` 至 `testvideos/video-60.mp4`。61 个视频的文件内容均不同，合计 255071567 字节。文件摘要只能发现逐字节相同的副本。另用 CPU 作业检查前 16 帧像素哈希与全片低分辨率近重复，不取保留集表现。官方索引缺少可靠的逐文件内容类别时，报告使用源 ID 与内容统计，避免推断标签。

610 校验[两段传输清单](../../../../packetization/datasets/segments.json)和完整视频档案，提取 61 项。611 与发布同秒启动，未能读取尚未生成的清单。612 发现 video-5 的容器计数与展示帧数不同。613 用同一文件的 MP4 编辑表和 FFmpeg `-xerror` 验证，按正常播放解码 139 帧，忽略编辑表解码 140 帧，后者等于容器记录的样本数。614 的 61 个源均正常解码至结束。保留原归档、正常播放和原切分，不补帧。

616 在修复版 `0f4d0cc` 用 OpenCV 4.11.0 完成[来源检查](../../../../packetization/datasets/README.md)，仅 video-5 触发双计数核验。1830 对视频未发现首 16 帧完全相同或达到近重复阈值的组合。该筛查不能排除同一原片的不重叠剪辑。维持开发 25、验证 12、保留 24 段。仅为开发视频计算了空间和时间灰度差分组。报告 `jobs/sources-616.json` 经 SFTP 校验，SHA-256 为 `32a3a77b4b1b8d03dbaf81427d94d77abeed7f536d0aeb9529478fe032bd5826`。

## 环境与执行顺序

1. 专用 Python 3.10.12 venv 位于 `$PACKET_ROOT/venv`。Slurm 576 安装 torch 2.7.1+cu128、torchvision 0.22.1+cu128、numpy 1.26.4、pillow 11.3.0 等，基础环境的 `pip check` 通过。
2. 其他依赖用已逐包比对 PyPI 哈希的 Linux cp310 wheel，传输包共 88565760 字节，SHA-256 为 `d29833f85426c30cd204dcd7313c3c5267aad58777dac39d3be43cb3a1e1c969`。Python 开发头文件来自 Ubuntu 22.04 的 libpython3.10-dev，解入专用目录，供作业内编译 torchac。完整版本以成功运行 bootstrap 后的 `env.freeze` 为准。
3. Slurm 577 已核验 Kodak 的 24 个成员，578 已核验 GRACE 两档模型与 60 个初始化文件。各档的清单位于 `assets/名称/manifest.json`。Slurm 579 编译 torchac，582 核验 45 个 wheel，584 完成离线安装、依赖自检与 137 项测试。[完整安装版本](../../../../packetization/slurm/requirements-linux.txt)将 pip 与 PySocks 的机器路径换成版本号。服务端原始 `env.freeze` 的 SHA-256 为 `8b088902a552638d4b99c77327f0ee1e41f4921659eed69e9db74c6e80a00052`。
4. [提交入口](../../../../packetization/slurm/README.md)按顺序运行 bootstrap、来源核查及真实样本 smoke。单段视频 probe 只提供硬件与上游接口联调证据。两套模型均须用正式清单验收并完成独立重复测试。
5. 完整作业目录为 `runs/标识-作业号`。[独立复算](../../../../packetization/analysis/README.md)核对同一版本的代码、环境、源文件、逐帧参考质量、轨迹、掩码和头部。原始输出、时间记录、服务器结果与校验摘要按作业号保留。

## 已知边界

- 这里按逻辑包擦除。分配单位、包数、每个包的容量向量、刷新事件与选择字段预算固定。实际网络上的编码字节和包长可能不同。该实验不足以推断 MTU 分片、真实时延或卡顿收益。
- GRACE 官方路径逐元素模拟擦除，作为原生控制单列。主实验在同一量化表示上用共同逻辑包轨迹，按五帧窗口维护接收端参考。
- ResiComp 原生 QLDS 首包使用包含端点的累计阈值。主实验沿用同一空间排序并统一切分容量，两者分别核验。
- 两个平台都保留估计源 BPP。LPIPS 计划在最终评测使用 SqueezeNet 1.1 和 LPIPS 0.1 标定权重。吞吐与质量分开记录。
