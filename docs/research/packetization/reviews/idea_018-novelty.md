# 018 独立新颖性审核

**PASS**，2027-01-01，独立审核人 nov018。仅允许[开发动机诊断](../proposals/idea_018.md)。

[RFC 6184 §13.4](https://www.rfc-editor.org/rfc/rfc6184.html#section-13.4)明确建议拉开同区域主编码与冗余编码以降低共失。[Ali 等 §3、§5.2](https://www.academia.edu/94503536/Packet_prioritization_for_H_264_AVC_video_with_cyclic_intra_refresh_line)利用刷新线位置和传播影响设置传输优先级。[Liang 等 §IV–V](https://web.stanford.edu/~bgirod/pdfs/LiangCSVT2008.pdf#page=9)讨论跨帧共失与交织。此处冻结已经存在的 P 码字、BPG 覆盖和传输顺序，固定每通道两端份额，交换相邻刷新位置的局部特征。

[GRACE 附录 B.2](https://www.usenix.org/system/files/nsdi24-cheng.pdf#page=20)的周期 30 与[实际整片入口](https://github.com/UChi-JCL/Grace/blob/14f1721663acd5d16ca776ce61b4a5860167d24d/grace-gpu.py#L632-L652)区分。这里使用 128 像素步长，第一块编号零，刷新在统一协议中是第 11 位。本帧覆盖能替代对应输出，上一块只能改变参考，需拆开归因。两端与对应刷新的间隔为 10 或 1，数据跨帧相隔 2 不变。

用同一 64 项响应表比较四臂，分别和同时切断两个刷新位与数据的相关，另存区域内外误差。中间数据位存在非零时须复核条件边际。若只有当前刷新有作用，不能声称已测出跨帧替代。
