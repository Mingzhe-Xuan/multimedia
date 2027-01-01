# 010　独立新颖性审核

**PASS**　2027-01-01。独立审核者 nov010 核查了[提案](../proposals/idea_010.md)及以下先例。现有实现足以否定单凭棋盘或步长提出的新颖性主张，允许按同配额、主包失守后的后继恢复这一可检验问题继续。

- [Im 与 Pearmain §2、图 1](https://www.cecs.uci.edu/~papers/icme06/pdfs/0001445.pdf#page=2)、[JM FMO](https://iphome.hhi.de/suehring/tml/doc/ldec/html/fmo_8c.html)、[MD-SVC §II-A](https://citeseerx.ist.psu.edu/document?doi=a7362cecc01e20eb5dcea2734e1a4446bdedfb45&repid=rep1&type=pdf#page=2)已分散运动邻块或复制恢复信息。
- [DCVC-HEM §3.2](https://arxiv.org/pdf/2207.05894#page=5) 的[互补掩码](https://github.com/microsoft/DCVC/blob/main/DCVC-family/DCVC-HEM/src/models/common_model.py#L76-L119)在运动分支用于两步熵编码。重排通道后与 B 的主包几何对应。[ReLViC 式 13](https://arxiv.org/html/2608.30202v1#S3.SS4)和[ResPCC §5.3](https://arxiv.org/html/2608.11845v1#S5.SS3)已有规则网格和局部映射。
- [NeuralMDC 图 4](https://arxiv.org/html/2412.07922v1)、[Fayaz 图 3](https://arxiv.org/html/2607.07823v1#S3.SS1)已研究运动受损与后续全收。此处在[固定 GRACE](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace-gpu.py#L429-L460) 上检验同通道配额、同主包成员时包外配对是否作用于后继，要求主包收到时差异减弱，并有等丢数对照。

P 同时改变同点标签碰撞和邻域覆盖。若要将效应进一步归因于邻域，应在棋盘奇偶组内成对置换两项。A1 两个偏移下每 3×3 平均空点 0.5，遍历全部 36 对为 0.25，不能把 A1 直接当作 IID30。
