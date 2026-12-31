# idea_003 新颖性独立审核

**PASS，只进入动机实验。** 2027-01-01，nov003 独立检索。[提案](../proposals/idea_003.md)保持两支同包关系和标量边际失率，检验参考漂移能否反转集中或分散的排序，以及无反馈发送端能否从历史中预判。这项干预与改变两支配对的 [002](../proposals/idea_002.md) 不同。

[VAPOR §§III-B、IV、VI-A](https://users.ece.northwestern.edu/~fzhai/publications/vapor_tim06.pdf#page=4) 已递推像素失真矩，明确区分像素方差和帧平均失真方差。[Masala 等 §§2–3](https://media.polito.it/web/res/2011/02/masala_dcc04.pdf) 已按分包后宏块失率更新 ROPE 矩。[Fayaz 等图 3](https://arxiv.org/html/2607.07823v1) 已检验后继全收。[WVTC 式 10、13–14](https://arxiv.org/html/2608.08698v1#S3.SS2) 已混排和惩罚重要度集中。所核文献未发现同一当前帧、相同丢包下参考引起的条件排序反转及无反馈利用。仅核对到 [GRACE 上游实现](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace-gpu.py#L666-L731)。

保留四格配对、全收后继、三档固定、抹除历史和均值加标准差对照。在相同干净参考组也估计历史增量以排除历史只补足内容。真实状态仅限归因。反转、传播或无反馈增量任一缺失即按预注册停止。
