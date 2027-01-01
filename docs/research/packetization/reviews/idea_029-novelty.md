# 029 独立新颖性审核

**PASS，限开发干预。** 独立上下文 nov029 于 2027-01-01 核查[登记](../proposals/idea_029.md)。可检验差异是在发送端无参考图时，根据假想运动丢失的位移误差，沿相同位置与轴向采样本帧合成校正残差，预测实际补偿损伤的排序，进而选择 024 的两种布局。

[Ottaviano 等 §5](https://www.cv-foundation.org/openaccess/content_cvpr_2013/papers/Ottaviano_Compressible_Motion_Fields_2013_CVPR_paper.pdf#page=5)已用图像梯度与运动量化误差内积近似扭曲失真。[Chang 等 §IV-A、V-A](https://escholarship.org/uc/item/9nt5c48b)无参考提取残差能量及运动统计预测丢帧可见性。[DMC-Net §3.2](https://arxiv.org/pdf/1901.03460#page=3)与[代码](https://github.com/facebookresearch/dmc-net/blob/main/code/dmcnet/model.py)利用运动与残差生成运动线索。方向敏感性及残差边界信息均有先例。

[NeuralMDC 图 4](https://arxiv.org/html/2412.07922v1)已有 GRACE 单支损坏，原 [GRACE §4.1](https://www.usenix.org/system/files/nsdi24-cheng.pdf#page=7)已有可逆随机布局。对照本地冻结 [补偿器](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/net.py#L95-L99)和[解码器](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace/net.py#L325-L356)，真实补偿依赖参考与平滑网络，残差另行相加。013、017、027 研究位移与形变，014 研究误差抵消，024 已检验当帧直接预测。尚未见相同的残差方向检验及共包决策链。

最小鉴别使用 75 个干净起点各十种运动擦除，固定真实补偿，只变代理。全图排序一致度至少 0.10，超过转向和错位各至少 0.02 且各至少 10 个源改善。另以同输入的一阶梯度沿位移投影平方、按残差能量归一化，检查有限位移有无必要。首关通过后仍需相同校准、同信息直接拟合和完整递推对照。单独判向成功不能证明分包收益。
