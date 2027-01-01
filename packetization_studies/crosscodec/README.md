# 跨模型分包复验

在冻结的 packetization 环境按 Slurm 运行。设置 PACKET_ROOT 和 STUDY_REV 后从仓库根目录提交
`sbatch --export=ALL packetization_studies/crosscodec/run.sh grace`，模型可选 grace、gracep、ssf3、ssf5、ssf7。
grace 读取原 2048 档冻结权重，gracep 读取同档 pretrained/2048.model，ssf5 读取 CompressAI
ssf2020-mse-5，另两档同理。额外权重放在 inputs/cross-v1 下并命名为 gracep.pt 和 ssf{3,5,7}.pt，哈希见 __init__.py。
使用 decision-706 的开发丢包和 external-756 的外部清单。输出 reports/cross-作业号.tar.gz，
含开发标签、策略系数、每段视频的输入标识、特征、动作、轨迹、估算码率和逐帧指标。

- adapters.py 负责原生编码和按收到的量化符号解码。GRACE 复用 BPG 刷新块，SSF 的运动和残差符号以条件均值为中心，擦除后补均值。保留模型内部参考的数值范围，画质使用裁到 [0,1] 的 RGB。
- __init__.py 负责按真实平面构造布局、四维特征和在线动作。每帧十个等符号预算逻辑包，额外的第 11 个事件只作用于 GRACE 两版的刷新块。超先验可靠，布局信令按共同 24 字节预算建模，其中 22 字节编码能量最高的 floor(C/10) 个通道。没有模拟熵流损坏或 MTU。
- __main__.py 将上次读取的 16 帧按长边 512、短边就近对齐 128 且至少 256 的规则统一缩放。25 个开发源、两种主包位置、每段三次 IID30 上枚举全部五帧二元动作，按模型重拟合 006 和 024，不微调编码器。测试复用 96 个视频各六类轨迹、五次重复。每五帧恢复干净参考，窗口内只共用相同动作前缀的接收状态。
- test_cross.py 验证容量、选择信令、与原布局一致和接收历史。每个作业另逐 P 帧校验全收图像与上游的一致性。

可选参数 `dcvc` 使用 [DCVC-DC](https://github.com/microsoft/DCVC/tree/cbdae87a5445114cdc7f48816da63ea80bdeac40/DCVC-family/DCVC-DC)
的 RGB PSNR 帧内、帧间检查点，统一索引 2。将两文件命名为 image.pt、video.pt，并将该版本
`git archive --format=tar.gz --mtime=@1798803757 HEAD:DCVC-family/DCVC-DC src` 归档为 dcvc.tar.gz，放入上述输入目录。
dcvc.py 从发送端提取运动和上下文的量化整数，按收到的符号及可靠超先验重算每个空间先验，
擦除位补零整数。每条路径分别传播重建帧、图像特征、运动特征及两种重建潜变量，全收时核对五项。

## 本机复核

将 external-756.tar.gz 和 cross-作业号.tar.gz 放在同一个目录，创建仅含各跨模型归档的
sha256sum 格式清单（每行哈希和文件名），运行
`python -m packetization_studies.crosscodec.report 目录 清单路径`。程序比对开发拟合、输入像素、
外部轨迹、动作前缀及全收误差，生成 cross-summary.csv 和 cross-paired.csv。
worst5 是逐视频 75 帧次中最低 4 项 PSNR 的均值。差值为 a 减 b，有 reference 时再减参考模型下的同项差值。
matched8-iid30 行为长突发对差值的影响。区间按数据集分层、整视频配对重采样一万次。
UNIQUE 按 P 帧像素摘要保留首次出现的 91 段。best 对两组候选分别在每次重采样中重新选优。
输出目录下的 cross.html 可离线切换条件和指标，使用的数值直接来自两份 CSV。

两种加载路径的归一化分别在 CPU 和 CUDA 进行。使用 `run.sh pixels` 的 Slurm 任务从原始视频
重新验证 121 段的 RGB、浮点误差和 770、772 的 P 帧浮点摘要。跨路径复核时给 report 追加
`--pixels 文件路径 --pixel-sha 哈希`，逐模型检查各自的浮点摘要，再用原始 RGB 摘要配对。
