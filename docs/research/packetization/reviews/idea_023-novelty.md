# 023 新颖性独审

**PASS，准入开发干预。** 独立审核人 nov023 核对[提案](../proposals/idea_023.md)与相关代码。在即时损伤相近、资源相同的两组神经残差通道之间，据两步后的预期损伤选择共同擦除的九个通道，可以区分即时质量与后继衰减。

[Duan 等 §III-B 式 5–6、§III-C](https://arxiv.org/pdf/2202.13209#page=3)已有单点激励分析。[Stuhlmüller 等附录 I 式 18–19](https://web.stanford.edu/~bgirod/pdfs/StuhlJSACJune2000.pdf#page=18)与 [Wang 等 §III](https://cecs.uci.edu/~papers/icme05/defevent/papers/cr1675.pdf#page=2)涉及误差谱、空间相关与插值。[De Vito 等 §III–IV](https://img.polito.it/web/res/2011/02/devito_mmsp2004.pdf#page=2)由当前失真与 GOP 位置估计后续损伤，分配 DiffServ 优先级。该预测可用于解释即时强度相同的组为何可能不需要区分。

[van der Schaar 与 Turaga 第 8–9 页](https://www.ece.ucdavis.edu/~akella/282S05/adaptivepacketization_final.pdf#page=8)同时改子带分包和重传。[Every Packet Counts §3.4](https://arxiv.org/html/2608.11096v1#S3.SS4)交织通道，[WVTC §III-B](https://arxiv.org/html/2608.08698v1#S3.SS2)按时间新颖度混排，[GRACE §4.1](https://www.usenix.org/system/files/nsdi24-cheng.pdf#page=7)随机分包。独审查看了公开[置零](https://raw.githubusercontent.com/UChi-JCL/Grace/master/grace/grace_gpu_interface.py)、[解码](https://raw.githubusercontent.com/UChi-JCL/Grace/master/grace/net.py)与[刷新](https://raw.githubusercontent.com/UChi-JCL/Grace/master/grace-gpu.py)代码及本地适配。网页未能调取指定提交，实测须核对上游锁。运动补偿还输入原参考，插值核是待验证的近似。

[008](../experiments/idea_008.md)重排运动通道位置并按实际 RGB 初始能量匹配。023 固定运动码字，交换残差通道集中与均分，在所有起点等能量注入。013 使用脉冲判断运动方向，016 切换整支，019 利用前帧符号，022 改变采样网格。可检验差异成立。

**最小鉴别**　先做 A0，含 008 式 2×2 平滑代理、错位脉冲及全部同位置替换。有效分歧不足 57 即止损。保留 008 有效窗口与本题完整卷积的差异。若继续，按登记核对全部 75 个起点等能量衰减差、自然传播方向和同一运动干预的交叉参考归因。仅超过反向不足以支持传播解释。
