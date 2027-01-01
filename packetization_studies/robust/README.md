# 四种布局的等预算抗丢包训练

在冻结的 packetization 虚拟环境设置 PACKET_ROOT 与完整 Git 提交号 STUDY_REV，
从仓库根目录执行 `sbatch --export=ALL packetization_studies/robust/run.sh gracep`
和 `sbatch --export=ALL packetization_studies/robust/run.sh ssf5`。
使用 inputs/cross-v1 下的两份预训练权重、25 段开发视频和 external-756 的 96 段外部清单。
每作业独立产生 reports/robust-作业号.tar.gz 及 checkpoints/robust-作业号 下的更新模块参数。
检查点名依次为种子、布局索引、训练步。重建时先载入对应预训练模型，再覆盖这些模块。

- __init__.py 实现十包等元素容量，每次随机置换包位。random 打散所有元素，concentration 集中能量最高的 floor(C/10) 个完整通道，其余随机，ranked 按通道能量排序后按元素数分十级，边界通道可能拆分，multi3 把相同头部元素均分到三包，其余随机。信令和超先验假定可靠，不估计实际 MTU。
- data.py 使用开发集前 16 帧中随机连续三帧，128×256 同位置裁剪和水平翻转。测试用外部视频第 11–16 帧，沿用 crosscodec 的缩放再中心裁成 256×256。首帧为共同无损参考，不额外插入刷新块。三次独立重复，IID30、IID10 和匹配 IID30 丢包总数的长突发。
- models.py 实现硬量化与直通梯度，更新运动和残差编解码器及 GRACE 的预测修正网络，冻结光流估计和熵模型。SSF 缺失符号补条件均值。两套模型按各自概率模型估算 P 帧 bpp。
- __main__.py 每个模型和种子均从同一检查点重新开始，Adam 学习率 2e-5，梯度范数上限 1，每批 8 段、连续两个 P 帧，参考在帧间截断梯度。训练损失为 0.75 × IID30 MSE + 0.25 × 全收 MSE + 估计 bpp / 2048。每臂 512 步、三个配对种子，不早停。CUDA 采样反向传播不保证逐位确定。中途只评测 IID30，零步及终点交叉测试所有网络、布局并记录 SSIM。
- test_robust.py 在本地和 Slurm 检查布局、配对、量化梯度。运行时对比原生全收路径、检查参数更新及有限性。
