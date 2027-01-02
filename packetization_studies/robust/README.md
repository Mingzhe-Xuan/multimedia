# 四种布局的等预算抗丢包训练

在冻结的 packetization 虚拟环境设置 PACKET_ROOT 与完整 Git 提交号 STUDY_REV，
从仓库根目录执行 `sbatch --export=ALL packetization_studies/robust/run.sh gracep`
和 `sbatch --export=ALL packetization_studies/robust/run.sh ssf5`。
使用 inputs/cross-v1 下的两份预训练权重、Vimeo-90K 七帧版训练集的 512 个随机序列和 external-756 的 96 段外部清单。
每作业独立产生 reports/robust-作业号.tar.gz 及 checkpoints/robust-作业号 下的更新模块参数。
关闭原作业号自动重排。恢复时将旧作业号作为模型名后的参数。仅接受同版本或 f09dc7a 这一训练实现相同的版本，校验配置、输入和四个权重摘要后复制完整组，未完成的组从预训练权重重跑。
检查点名依次为种子、布局索引、训练步。重建时先载入对应预训练模型，再覆盖这些模块。

- __init__.py 实现十包等元素容量，每次随机置换包位。random 打散所有元素，concentration 集中能量最高的 floor(C/10) 个完整通道，其余随机，ranked 按通道能量排序后按元素数分十级，边界通道可能拆分，multi3 把相同头部元素均分到三包，其余随机。信令和超先验假定可靠，不估计实际 MTU。
- vimeo.py 使用 [Kaggle 七帧版](https://www.kaggle.com/datasets/wangyifeifei/vimeoooooo) 的 archive.zip。按字节读取 0–148906 和 87794501744–87870001860，保存为 vimeo.lists 和 vimeo.index。执行 `python packetization_studies/robust/vimeo.py 目录` 校验哈希和官方训练、测试清单互斥性。用固定种子 73177 从 64612 条训练序列无放回抽取 512 条，生成 ranges.txt。每行是四位编号和字节闭区间，分别请求同一 ZIP 存为 inputs/vimeo90k/sept/编号.chunk，该目录同时放 vimeo.lists。运行时检查文件名、帧数和每个成员的 CRC。
- data.py 使用七帧中随机连续三帧，128×256 同位置裁剪和水平翻转。测试用外部视频第 11–16 帧，沿用 crosscodec 的缩放再中心裁成 256×256。首帧为共同无损参考，不额外插入刷新块。三次独立重复，IID30、IID10 和匹配 IID30 丢包总数的长突发。
- models.py 实现硬量化与直通梯度，更新运动和残差编解码器及 GRACE 的预测修正网络，冻结光流估计和熵模型。SSF 缺失符号补条件均值。两套模型按各自概率模型估算 P 帧 bpp。
- __main__.py 每个模型和种子均从同一检查点重新开始，Adam 学习率 1e-4，第 385 步降至 1e-5，梯度范数上限 1，每批 32 段、连续两个 P 帧，参考在帧间截断梯度。训练损失为接收 MSE + 估计 bpp / 128。按 [GRACE](https://www.usenix.org/system/files/nsdi24-cheng.pdf) 每帧独立以 80% 概率全收，余下等概率丢 1 到 6 包，均匀无放回抽取。另设全收微调对照。采用更大批量，裁剪、时间窗口、降学习率时点和步数均为本实验设定。命令末尾加 probe 可仅测显存。每臂 512 步、三个配对种子，不早停。CUDA 采样反向传播不保证逐位确定。中途只评测 IID30，零步及终点交叉测试所有网络、布局并记录 SSIM。
- test_robust.py 在本地和 Slurm 检查布局、配对、量化梯度。运行时对比原生全收路径、检查参数更新及有限性。

敏感性对照在提交和汇总时均设置环境变量 `VIMEO_LR=low`，只将初始学习率改为 1e-5，衰减后为 1e-6。主实验默认 `VIMEO_LR=main`。不同学习率必须分目录汇总。

若临时停用某张卡，在提交时导出 `VIMEO_AVOID_GPU=2`（按实际需避开的编号设置）。本集群的单卡任务会在运行前核对 Slurm 和 CUDA 两个设备编号，匹配且不在排除范围才启动，否则退出码为 86。不会修改设备映射。

## 训练集规模消融

默认 `VIMEO_COUNT=512` 保持原协议。生成索引、提交作业和汇总时统一设置 `VIMEO_COUNT=2048` 可扩展为 2048 条。使用同一清单，vimeo.py 生成 ranges2048.txt，前 512 行与 ranges.txt 相同，仅需补齐 0512.chunk 到 2047.chunk。训练仍从预训练权重开始，不能继承小训练集的训练结果。2048 组用独立随机流从 2048 个序列中无放回抽取每批 32 条，回放原 512 组抽样的随机数消耗，保持时间窗口、位置、翻转、丢包与布局种子一致。

同档学习率下，两个归档目录都需包含对应的 robust.sha256。执行 `python -m packetization_studies.robust.scale 小目录 大目录` 校验配置、训练清单前缀、逐步抽样摘要及基线一致性，输出大目录下的 scale.csv。分别用 `VIMEO_LR=main` 与 `VIMEO_LR=low` 运行。change 为 2048 减 512，random-concentration 等为两种策略的差值。low 和 high 是按训练种子和数据集内视频配对重采样的变化区间，unique 列每个唯一测试像素窗口仅取一次。control 指相对全收微调的同测试布局差值。

## 配对统计

将两份评估归档放在同一目录，按 sha256sum 格式创建清单，每行写 SHA-256 与归档文件名。
执行 `python -m packetization_studies.robust.report 归档目录 清单路径`，输出逐种子曲线
robust-scores.csv、逐项配对区间 robust-pairs.csv 和离线交互页面 robust.html。
汇总检查 30 次训练的样本和丢包日程、更新记录、输入像素、测试事件及检查点标识。

own 使用与训练相同的布局（不含全收对照），uniform 对四个测试布局等权。每段 15 个接收帧次，
tail 为其中最低 PSNR，PSNR 上限 80 dB，pass_pct 用每个检查点自己的全收 MSE 两倍作阈值。
early 是 IID30 下 0 至 128 步相对第 0 步的 PSNR 增益曲线按梯形法积分后除以 128。
配对差值为 a 减 b。对 3 个训练种子和按数据集分层的 96 段视频分别重采样，共 10000 次。
区间不校正多重比较，种子较少，只作探索。中间检查点只记录 IID30，不测 SSIM。
