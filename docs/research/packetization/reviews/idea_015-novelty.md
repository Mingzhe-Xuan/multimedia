# 015 独立新颖性审核

**PASS**，2027-01-01。独立审核人 nov015 仅准许[开发诊断 A1](../proposals/idea_015.md)。

[Psannis 与 Ishibashi §2–3、图 1–4](https://ruomoplus.lib.uom.gr/bitstream/8000/579/1/PSANNIS%20Nagoya%20Institute%20of%20Techology%202008%20IEICE%20JAPAN.pdf#page=3)已有棋盘分组后分片与四邻保护。[JM 棋盘](https://iphome.hhi.de/suehring/tml/doc/ldec/html/fmo_8c_source.html#l00369)和[分组编码顺序](https://iphome.hhi.de/suehring/tml/doc/lenc/html/image_8c_source.html#l00187)并未直接证明网络如何发送。[NeuralMDC 图 4](https://arxiv.org/html/2412.07922v1)和 [ReLViC 图 14](https://arxiv.org/html/2608.30202v1)也已有运动敏感性和空间分散对照。

本题固定 GRACE 解码、六个承载槽、每通道各份大小及外围。仅改变相关丢失时同半与跨半的共同擦除，预测保住一半的同通道邻居会增加过线数。004、005、010、013 分别研究一般位序、宽度、核心失守、同点方向组合，未隔离这个条件。

用 75×64 真实响应重算平稳 EP5 原位序和组内 36 种位序均值。按[上游实现](https://raw.githubusercontent.com/wsxtyrdd/ResiComp/master/network/packet_tracer.py)核验平均增益（百分点）等于 100 × (0.11385 J₂ + 0.08990 J₃ + 0.02010 J₄)。依次为丢两份、丢三份和剩两份时同半对跨半的达标差。末项无完整子格。完整子格概率提高 20.375 个百分点不代表画质会同幅提高。保留原门槛，通过后先检查公共置乱。若进入 B2，增列同预算 JM 移植，半内按行连续切三片，分别复核两种位序和相同选择器。
