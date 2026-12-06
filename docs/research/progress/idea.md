# Remembering Together: Long-Term Video Memory through Sparse Edge–Cloud Exchange

## 1. Introduction

Edge–cloud collaboration offers a way to build long-term memory from continuous video. Edge devices on robots, fixed cameras, or mobile platforms observe events as they happen. More capable models in the cloud can interpret selected observations and connect them to earlier events, giving the system a persistent history for later queries and decisions [1, 2]. This history can support questions about how equipment changed state, when an object was last seen, or whether an action occurred more than once [3, 4].

Continuous uploads consume bandwidth, and frequent requests and responses add network traffic and round-trip delay [5, 6, 7]. A short edge buffer and selective communication offer an alternative. The edge temporarily retains raw video, and the cloud receives selected evidence for its long-term memory. This shifts the problem to selection. The system must decide which observations to transfer while the evidence is still available, often before a downstream query is known.

**Cloud-driven retrieval can arrive after the evidence expires.** A cloud model can use a query or its current memory to identify missing evidence and request it from the edge [2, 7, 8]. This allows the more capable model to specify what it needs, provided the relevant footage remains in the edge buffer when the request arrives. In a timestamp audit of 3,799 MemInStream questions, a 30-second FIFO buffer would already have evicted all annotated evidence for 55.4% of questions at query arrival, before any request latency [9]. An edge device therefore needs a way to initiate uploads before eviction, even if the cloud has yet to request that specific clip. [FIFO audit](../experiments/hbf_pilot/README.md#提问时全部标注证据已过期)

**Edge-driven selection can act in time, but can misjudge what matters.** Existing video systems filter frames using local changes or distill observations into compact visual features and captions during capture [1, 5]. A lightweight edge vision–language model can identify candidate changes, yet misread the details or overlook their relevance to earlier events. Its upload history also gives only a partial account of what the cloud learned. The same view may supply a missing detail in one cloud memory and repeat an established fact in another. Acting before eviction addresses the timing problem, while the quality of the selection still depends on what the edge can detect and what it knows about the cloud's memory.

We propose a **joint edge–cloud memory** that combines proactive, deadline-aware uploads with sparse cloud guidance. The edge uses its live observations and knowledge of cache expiry to initiate transfers. The cloud analyzes received evidence against its longer history and feeds back two kinds of information: what its memory already covers and which unresolved facts would benefit from another observation. The edge matches these records to locally visible entities and events. Coverage helps suppress repeat evidence, and a matching evidence need raises the priority of a candidate while its source video is still buffered. The edge can still act on a new local change between exchanges, without waiting for an individual cloud request.

On **⟨evaluation datasets⟩**, chronological replay at matched answer quality, evidence recall, and message frequency yields **⟨percentage change in total uplink and downlink bytes relative to the strongest baseline⟩**. At matched communication budgets, recall of evidence at risk of eviction changes by **⟨percentage points⟩**. To isolate the two mechanisms, an ablation that replaces proactive uploads with cloud requests measures **⟨change in evidence missed because of expiry⟩**. Disabling cloud evidence needs while retaining coverage feedback measures **⟨change in the share of uploaded clips that add independently verified facts⟩**. Together, these comparisons test whether early upload preserves expiring evidence and whether cloud guidance improves the edge's choice of what to send.

## 2. Related Work

**Edge–cloud video memory.** Focus builds inexpensive indexes during ingestion for later video queries [10]. Long-video models subsequently developed methods to consolidate earlier observations into bounded memory, including sparse visual tokens, consolidated activations, and separate stores for temporal context and visual detail [11, 12, 13]. More recent work targets selective retention under a fixed budget, evidence preservation under delayed queries, and memory construction guided by pseudo-queries [14, 15, 16]. These methods clarify what a memory builder can do with observations it has already seen. In a distributed system, a separate decision controls which observations reach the builder at all. Co-VStream, for example, sends compressed features and captions from the edge and fuses entities in the cloud after transmission [1]. Our joint memory lets the cloud's evolving history also inform later uploads.

**Cloud-driven evidence retrieval.** DIVA queries video stored on the camera, and DDS uses a low-quality stream to request higher-quality regions from the edge [6, 17]. SpotEM selects clips based on a question, and Venus uses hierarchical edge memory to retrieve keyframes at query time [18, 19]. In newer edge–cloud video systems, SCOPE turns a question into an observation plan, Muse uses its cloud memory to guide requests for supplementary frames, and SECU couples edge-side semantic filtering with cloud-side content probing [2, 7, 8]. These systems establish the value of letting the cloud specify the evidence it needs. When a request targets a specific past clip, its success depends on the clip remaining accessible. Our feedback can instead describe a standing evidence need that the edge applies to matching observations while it can still send them.

**Edge-driven selection.** Reducto uses low-cost changes between frames to filter video before transmission. Later approaches take advantage of richer edge representations, including compact captions and features for cloud memory construction and keywords for selective offloading [1, 2, 5]. This places the transmission decision close to the observation and allows it to be made before the buffer evicts the source. It also leaves the device to infer which visible changes matter to the cloud from a limited view of both the current scene and the cloud's accumulated history. Joint memory retains the edge's ability to act ahead of eviction and supplies cloud-side information to help it prioritize among the observations it can detect.

**Cloud feedback and receiver knowledge.** Decoder-side information and distributed cache summaries established ways to exploit knowledge already available at the receiver [20, 21]. Semantic communication extends this principle through contextual memory, cooperative knowledge updates, and accumulated receiver context [22, 23, 24]. In edge–cloud vision systems, REACT uses asynchronous cloud detections to refine near-term edge predictions, MemoVAD feeds verified prototypes back to the edge for anomaly detection, and CST-VIoT selects evidence using a receiver-state mirror maintained from acknowledged structured messages [25, 26, 27]. Our feedback describes both what the cloud has confirmed and what evidence its history still lacks. These records guide multiple pre-eviction uploads for an evolving long-term memory, before a specific downstream query arrives.

## 3. Method

### 3.1 Motivation and decision setting

Let \(X_t\) be the current video block, \(z_t\) its lightweight edge representation, \(H_t\) the local observation and upload history, and \(M_t\) the cloud memory at the time of a decision. Even at fixed \(z_t\) and \(H_t\), the useful information in \(X_t\) can depend on \(M_t\). Let \(U\) measure retained evidence for later tasks and let \(\mathcal W(M_t,X_t)\) be the memory that would result from processing the block. The marginal value of forwarding it is
\[
\Delta_t = U\bigl(\mathcal W(M_t,X_t)\bigr)-U(M_t).
\]
A novel observation can resolve a gap in \(M_t\), while another view of a well-supported fact may add little. This value describes the decision problem. Future questions and the complete \(M_t\) are unavailable to the online edge policy.

Each block has a deadline set by the bounded raw-video buffer. The edge knows \(z_t\), its buffer and deadlines, and the feedback already delivered. The cloud sees its own memory and past uploads. The edge is therefore in a position to decide when to act, and the cloud is in a position to say which facts are already covered and which evidence could complete its history. The communication budget limits both bytes and message frequency.

### 3.2 Deadline-aware uploads guided by joint memory

**Cloud memory and evidence needs.** A stronger frozen model interprets received clips in the context of earlier evidence and adds supported facts to the cloud memory with timestamps and provenance. From this history, it can identify grounded gaps, such as a state transition whose outcome is missing or an object whose identity remains unresolved. It describes a gap with a key the edge can match and a cue for useful evidence, such as a close view of an object or a view of its state after an operation. Both confirmed coverage and evidence needs can be represented as \(m=(j,k,s,\Omega,v)\). The record identifier \(j\) supports revisions, \(k\) links the record to a locally recognizable entity or scene, \(s\) is a confirmed fact or an unmet evidence need, \(\Omega\) specifies the relevant entity, attribute or event and time scope, and \(v\) identifies the revision. The cloud returns a bounded batch of new, revised, or resolved records at downlink opportunities.

**Proactive evidence selection.** A frozen lightweight edge model proposes candidates, and cheap visual cues flag changes that its coarse descriptions may miss. The edge matches eligible observations against the feedback it has received. A coverage match can suppress redundant evidence when the entity, fact, and temporal scope agree and no local cue indicates a change. A match to an unmet evidence need raises a candidate's priority. A locally detected new event or change remains eligible even when no cloud need has arrived. At an uplink opportunity, the edge prioritizes detected changes and candidates matching active needs, then unresolved observations, with earlier expiry breaking ties within each priority group. It sends selected frames or clips with capture timestamps and the descriptor used for matching. All uploaded evidence must still be accessible in the buffer at selection time. A need received too late to recover a particular clip can guide a later matching observation while its scope remains valid.

**Reuse and evaluation.** The edge uses received records until they are revised, resolved, or expire. New uploads can resolve a cloud need or reveal another gap, so later feedback can change future choices without requiring a round trip for each candidate. Chronological replay compares this exchange with cloud-driven retrieval, local edge-driven selection, and capture-time compressed streaming under comparable buffers, compute, and communication limits. It charges both directions for their bytes and messages. The ablations separately remove proactive, pre-eviction uploads and cloud evidence needs, keeping coverage feedback in the latter case. Alongside downstream answer quality, the evaluation reports evidence recall, clips that expire before a request can be fulfilled, and the share of uploads that add independently verified facts.

## References

1. Xu Liu, Guikun Chen, Zihao Yan, Kanzhi Wu, and Wenguan Wang. 2026. *Co-VStream: Edge-Cloud Collaboration for Understanding of Long Video Streams*. arXiv:2606.22804. [Source](https://arxiv.org/html/2606.22804v3)
2. Cheng Pan et al. 2026. *Towards Semantic-Aware Edge-Cloud Collaboration for Cost-Efficient Video Understanding*. IEEE ICDCS. [Source](https://doi.org/10.1109/2575-8411.2026.00122)
3. Kristen Grauman et al. 2022. *Ego4D: Around the World in 3,000 Hours of Egocentric Video*. CVPR. [Source](https://openaccess.thecvf.com/content/CVPR2022/papers/Grauman_Ego4D_Around_the_World_in_3000_Hours_of_Egocentric_Video_CVPR_2022_paper.pdf)
4. Jingkang Yang et al. 2025. *EgoLife: Towards Egocentric Life Assistant*. CVPR. [Source](https://openaccess.thecvf.com/content/CVPR2025/papers/Yang_EgoLife_Towards_Egocentric_Life_Assistant_CVPR_2025_paper.pdf)
5. Yuanqi Li et al. 2020. *Reducto: On-Camera Filtering for Resource-Efficient Real-Time Video Analytics*. ACM SIGCOMM. [Source](https://doi.org/10.1145/3387514.3405874)
6. Kuntai Du et al. 2020. *Server-Driven Video Streaming for Deep Learning Inference*. ACM SIGCOMM. [Source](https://web.cs.ucla.edu/~ravi/CS239_F20/papers/dds.pdf)
7. Yihe Weng et al. 2026. *Recall Before Glimpse: A Memory-based Device-Cloud Collaborative System for Online Video Understanding on Mobile Devices*. arXiv:2612.01295. [Source](https://arxiv.org/html/2612.01295v1)
8. Wenhao Zou, Zhijie Cai, Minchen Yu, Zongshuai Zhang, and Guangxu Zhu. 2026. *Think in Cloud, Look at Edges: Semantic-Driven Query Decomposition for Efficient Video Reasoning*. ICML. [Source](https://proceedings.mlr.press/v306/zou26a.html)
9. Zhenqi He et al. 2026. *MemInStream: Memorizing or Merely Recognizing? Rethinking Streaming Video Memory Evaluation*. arXiv:2611.15640. [Source](https://arxiv.org/abs/2611.15640)
10. Kevin Hsieh et al. 2018. *Focus: Querying Large Video Datasets with Low Latency and Low Cost*. USENIX OSDI. [Source](https://www.usenix.org/conference/osdi18/presentation/hsieh)
11. Enxin Song et al. 2024. *MovieChat: From Dense Token to Sparse Memory for Long Video Understanding*. CVPR. [Source](https://openaccess.thecvf.com/content/CVPR2024/papers/Song_MovieChat_From_Dense_Token_to_Sparse_Memory_for_Long_Video_CVPR_2024_paper.pdf)
12. Ivana Balažević, Yuge Shi, Pinelopi Papalampidi, Rahma Chaabouni, Skanda Koppula, and Olivier J. Hénaff. 2024. *Memory Consolidation Enables Long-Context Video Understanding*. ICML. [Source](https://proceedings.mlr.press/v235/balazevic24a.html)
13. Haoji Zhang et al. 2025. *Flash-VStream: Efficient Real-Time Understanding for Long Video Streams*. ICCV. [Source](https://arxiv.org/abs/2506.23825)
14. Haonan Ge, Yiwei Wang, Hang Wu, and Yujun Cai. 2026. *What Should a Streaming Video Model Remember?*. arXiv:2606.16353. [Source](https://arxiv.org/abs/2606.16353)
15. Le Tu Ngoc Minh, Jinyeong Lim, and Dongsu Han. 2026. *ProtoKV: Streaming Video Understanding under Delayed Query with Summary-State Memory*. ICML. [Source](https://proceedings.mlr.press/v306/minh26a.html)
16. Shuning Wang et al. 2026. *Remembering with Foresight: Pseudo-Query Guided Memory for Streaming Video Understanding*. arXiv:2611.36475. [Source](https://arxiv.org/abs/2611.36475)
17. Mengwei Xu, Tiantu Xu, Yunxin Liu, and Felix Xiaozhu Lin. 2021. *Video Analytics with Zero-streaming Cameras*. USENIX ATC. [Source](https://www.usenix.org/conference/atc21/presentation/xu)
18. Santhosh Kumar Ramakrishnan, Ziad Al-Halah, and Kristen Grauman. 2023. *SpotEM: Efficient Video Search for Episodic Memory*. ICML. [Source](https://proceedings.mlr.press/v202/ramakrishnan23a.html)
19. Shengyuan Ye et al. 2026. *Venus: An Efficient Edge Memory-and-Retrieval System for VLM-based Online Video Understanding*. IEEE INFOCOM. [Source](https://arxiv.org/abs/2512.07344)
20. Aaron D. Wyner and Jacob Ziv. 1976. *The Rate-Distortion Function for Source Coding with Side Information at the Decoder*. IEEE Transactions on Information Theory, 22(1), 1–10. [Source](https://web.mit.edu/6.962/www/www_fall_2001/kusuma/wynerziv.pdf)
21. Li Fan, Pei Cao, Jussara Almeida, and Andrei Z. Broder. 1998. *Summary Cache: A Scalable Wide-Area Web Cache Sharing Protocol*. ACM SIGCOMM. [Source](https://pages.cs.wisc.edu/~cao/papers/summarycache.html)
22. Huiqiang Xie, Zhijin Qin, and Geoffrey Ye Li. 2023. *Semantic Communication with Memory*. arXiv:2303.12335. [Source](https://arxiv.org/abs/2303.12335)
23. Shuling Li et al. 2026. *Cooperative Semantic Knowledge Base Update for Semantic Communication Networks*. IEEE Transactions on Communications, 74, 1391–1405. [Source](https://ieeexplore.ieee.org/document/11263974/)
24. Xingyu Chen et al. 2026. *From Bits to Tokens: Knowledge-Driven Generative Communication of Multimodal Data*. USENIX NSDI. [Source](https://www.usenix.org/conference/nsdi26/presentation/chen-xingyu)
25. Anurag Ghosh et al. 2023. *REACT: Streaming Video Analytics On The Edge With Asynchronous Cloud Support*. ACM/IEEE IoTDI. [Source](https://www.microsoft.com/en-us/research/publication/react-streaming-video-analytics-on-the-edge-with-asynchronous-cloud-support/)
26. Guo Li et al. 2026. *MemoVAD: Resource-Efficient Video Anomaly Detection via Dynamic Semantic Memory in Edge Computing Scenarios*. IJCAI. [Source](https://ijcai.org/proceedings/2026/618)
27. David Elias Emmanuel and Anil Fernando. 2027. *Reliable counterfactual semantic transmission for bandwidth-efficient visual IoT in intelligent environments*. Journal of Reliable Intelligent Environments, 13, article 1. Published online 30 November 2026. [Source](https://link.springer.com/article/10.1007/s40860-026-00281-7)

---
我建议这次开题彻底收敛到一个核心研究问题：端云智能不对称条件下，如何通过记忆与通信的协同设计，以最低的通信成本构建高质量的云端长期记忆。

保留你最初的双层 Memory Bank 架构，不再引入 Hindsight、Confidence 或复杂的 Buffer 生命周期管理。Buffer 只是系统的资源约束，而不是研究主体。

下面按照一份完整的研究开题组织，包括研究背景、相关工作、创新性分析、科学问题、技术路线、数学建模、实验设计及研究风险。

1. 研究题目（Research Title）
Communicate to Remember, Remember to Communicate
Memory–Communication Co-design for Resource-Constrained Edge–Cloud Intelligence

中文题目：面向资源受限端云智能的记忆与语义通信协同优化研究

可以考虑以下几个备选标题：
Title 侧重点
Communicate to Remember, Remember to Communicate 记忆与通信的双向耦合
Memory-Guided Semantic Communication under Asymmetric Edge–Cloud Intelligence 端云智能不对称
Learning What to Communicate from What the Cloud Remembers 云端知识驱动的信息选择
Decision-Oriented Memory for Efficient Edge–Cloud Video Understanding 面向通信决策的端侧记忆

我更推荐第一个作为研究主题，第四个作为后续具体算法论文的标题。
2. 研究摘要（Abstract）
随着视觉语言模型（Vision-Language Models, VLMs）的快速发展，智能眼镜、移动机器人及可穿戴设备正在从面向即时任务的感知系统，逐步演化为能够持续观察、积累知识并支持长期推理的智能系统。然而，端侧设备有限的计算、存储和通信资源，使得长期多模态记忆的构建面临严峻挑战。

现有端云协同视频理解系统主要通过压缩视觉观测或者按需检索历史证据来降低通信成本。前者通常侧重观测本身的冗余，未充分利用接收方已经积累的知识；后者则依赖相关历史证据在查询到达时仍然可用，在端侧存储严格受限的情况下可能面临不可逆的信息丢失。

本研究关注一种由端云资源与智能不对称引起的通信决策问题：端侧掌握当前原始观测并负责决定传输内容，而云端具有更强的语义理解能力和更加丰富的长期记忆。端侧虽然知道自己传输了哪些数据，却未必知道云端从这些数据中获得了哪些知识，因此难以准确估计新观测对云端记忆的边际价值。

为此，本研究拟提出一种记忆与通信协同优化框架，在端侧维护面向通信决策的紧凑记忆代理，并通过选择性视频上传与云端知识反馈形成闭环。不同于传统面向内容重建或问答性能的记忆压缩，本研究旨在保留与未来通信决策相关的知识，以有限的端侧存储及计算开销，减少冗余上传并控制不可逆的信息损失。

最终，本研究将建立端侧记忆容量、计算开销、双向通信成本及云端长期记忆质量之间的关系，探索资源受限条件下高效、持续的端云协同智能机制。

1. 研究背景与 Motivation
3.1 从即时智能到持续智能
传统端云协同推理通常具有明确的输入和任务。
\[
x_t\longrightarrow f(x_t)\longrightarrow y_t
\]

系统只需要决定当前任务应该由端侧处理，还是卸载至云端。

但对于持续运行的多模态智能系统，观测本身需要被转化为长期记忆：
\[
x_1,x_2,\ldots,x_t
\longrightarrow M_t
\longrightarrow \text{Future Tasks}
\]

例如，一副全天运行的 AI 眼镜可能需要支持：

- 用户昨天将某个物体放在了哪里？
- 今天一共发生了多少次某类事件？
- 某个物体的状态何时发生变化？
- 用户过去一周有哪些活动规律？
- 两个相隔很长时间的事件之间有什么联系？
此时，数据采集阶段并不知道具体的未来用户问题。

通信的目标也不再只是完成当前推理，而是构建能够支持未来多种任务的知识基础。
3.2 三重端侧资源约束
Storage

无法长期保留全部原始视觉观测

Computation

无法独立完成高质量的长期语义理解

Communication

无法持续上传全部原始视频

持续视频采集的存储与通信开销
视频编码码率
4 Mbps

每日运行时间
12 小时

可用于视频缓存的空间
128 MB

每日视频数据量21.6 GB

原始视频可保留时间4.3 分钟

30 天累计数据量648.0 GB

相对每日视频的缓存容量0.59%

用于说明资源矛盾的计算示例，采用恒定编码码率与十进制存储单位，未计入协议、音频和模型运行开销，并非具体设备实测结果。
在这些约束下，端侧既不能成为完整的智能系统，也不能仅仅作为被动的数据提供者。

必须进行主动的、具有语义选择性的通信。
3.3 现有端云架构的局限
Paradigm I：Cloud-only

Paradigm II：Edge-only

Paradigm III：Observation-centric Collaboration

Paradigm IV：Memory-centric Collaboration（Ours）

前三种范式主要研究如何高效地处理和传输观测。

本研究进一步考虑：随着云端记忆不断积累，过去通信所获得的知识，能否反过来改变未来观测的通信价值？

1. 国内外研究现状与创新边界（Related Work）
这部分不再按照各个组件进行机械式查新，而是比较不同工作所解决的完整研究问题。
4.1 Query-driven Edge–Cloud Video Understanding
代表工作：
工作 主要研究内容
DIVA, USENIX ATC 2021 本地保存视频，查询到来后通过端云协同进行渐进式分析。 USENIX
Muse, arXiv 2026 持续同步压缩视觉 Token，在云端记忆不足以回答问题时请求额外视觉证据。 arXiv

Muse 尤其具有代表性。它维护端侧 Frame Cache 和云端压缩视觉记忆，根据当前用户问题判断是否需要补充视觉证据。其公开方法描述中，没有将严格受限的端侧原始视频淘汰作为主要优化对象。

arXiv

我们的区别：

这类方法的重点是如何利用已经存在的历史证据，而本研究关注如何在原始证据无法长期保存的情况下，提前选择值得通信的信息。
 Muse Ours
优化阶段 查询响应与记忆使用 记忆构建
证据需求 由当前查询产生 未来具体查询未知
主要决策 从已有缓存中检索什么 主动向云端传输什么
优化目标 查询准确率、时延和通信 长期记忆质量和总通信成本

这里不能简单声称 Muse 假设端侧内存无限。更严谨的表述是：其额外证据获取机制依赖相关历史观测在查询时仍然可用。
4.2 Proactive Edge–Cloud Video Memory Construction
代表工作：

Co-VStream: Edge-Cloud Collaboration for Understanding of Long Video Streams，Liu et al., 2026。

Co-VStream 在端侧提取压缩视觉特征和语义描述，在云端建立实体图与全局视觉上下文，并在用户查询到来时启动复杂推理。它是与本研究应用场景最接近的工作之一。

arXiv

我们的区别：

Co-VStream 主要研究如何从视频流中提取紧凑表示。本研究则关注端侧如何依据云端已经获得的知识，主动判断当前观测是否值得传输。

这一差异可以表示为：
\[
\underbrace{V(B_t)}*{\text{Observation-centric}}
\quad\longrightarrow\quad
\underbrace{V(B_t\mid M_t^c)}*{\text{Memory-centric}}
\]

值得注意的是，Co-VStream 已经在云端使用自然语言蕴含判断进行实体融合。这说明语义去冗余本身不是新问题，但其主要融合机制发生在相关信息上传之后。

arXiv

我们的研究希望将这种接收方知识感知的决策部分下沉至端侧，从通信源头减少冗余。
4.3 Memory-assisted Edge–Cloud Inference
MemoVAD: Resource-Efficient Video Anomaly Detection via Dynamic Semantic Memory in Edge Computing Scenarios，Li et al., IJCAI 2026。

MemoVAD 将云端 VLM 核验后的语义原型反馈至端侧，通过动态语义记忆改善本地异常检测，并减少云端调用。

IJCAI

它已经证明了一种端云知识反馈闭环的可行性。

但其记忆的主要用途是提高端侧完成当前检测任务的能力，而本研究的端侧记忆旨在估计当前观测对远端长期记忆的边际贡献。

两者对应不同的决策目标：
\[
\text{MemoVAD: }
\quad
\text{Can the edge solve the current task?}
\]

\[
\text{Ours: }
\quad
\text{Does the cloud need this observation?}
\]

一个端侧能够充分理解的观测，仍然可能是云端尚未掌握的重要历史事件。因此，面向本地任务的模型卸载策略并不直接适用于我们的研究目标。
4.4 Knowledge-driven Semantic Communication
代表工作 与本研究的关系
Semantic Communication with Memory, Xie et al., 2023 利用上下文记忆支持语义通信及后续问答。 arXiv
Efficient Knowledge Base Synchronization in Semantic Communication Network, WCNC 2024 利用知识蒸馏和压缩实现知识库同步。 IEEE Xplore
From Bits to Tokens, NSDI 2026 利用预训练知识与增量上下文实现任务相关的多模态通信。 USENIX
Cooperative Semantic Knowledge Base Update for Semantic Communication Networks, TCOM 2026 在有限通信预算下选择和共享知识，以改善语义传输。 IEEE Xplore

这些工作与本研究具有共同理念：接收方已有知识可以减少需要显式传输的信息。

但我们关注的不是一般性共享知识库，而是一个持续变化、由云端更强模型从历史观测中提取的经历记忆（Episodic Memory）。

因此，需要处理发送方无法完整重建接收方知识的特殊情况。
4.5 Receiver-state-aware Communication
这一类工作是本研究最需要正面比较的理论和系统基础。
Summary Cache, SIGCOMM 1998
Fan et al. 利用紧凑摘要维护其他网络节点的缓存状态，通过低频更新减少不必要的网络查询。

数字对象标识符

其核心机制与本研究的端侧记忆代理相似，但传统缓存摘要主要判断确定的数据对象是否存在，而本研究需要判断有损、开放式视觉语义是否已被远端记忆覆盖。
CST-VIoT, 2026
Counterfactual Semantic Transmission for Visual IoT 在端侧维护接收方语义状态镜像，根据当前观测与镜像的差异选择必要语义信息。该工作已明确实现 Receiver-state-conditioned Transmission。

Springer

这是与我们最接近的通信决策机制。

但是，其接收方状态由端侧发送的结构化语义信息确定，并针对明确的任务决策进行优化。

我们的云端大模型则可能从上传的原始观测中提取端侧没有获得的知识。

因此：

CST-VIoT 的关键问题是语义状态同步；我们还需要处理语义知识产生过程本身的不对称。
4.6 综合研究差异
工作 采集阶段选择性通信 云端知识指导上传 云端自主产生丰富语义 面向长期记忆任务
DIVA 非核心 查询时 部分 ✓
Muse 压缩同步 查询时 ✓ ✓
Co-VStream ✓ 非核心 部分 ✓
MemoVAD ✓ 通过端侧原型 ✓ 非核心
Mem-DeepSC ✓ 利用记忆 非核心 文本任务
KDC ✓ 利用共享知识 ✓ 非核心
CST-VIoT ✓ 接收方状态镜像 非核心 非核心
Ours ✓ ✓ ✓ ✓

根据本次核对的公开方法与摘要归纳。“非核心”不表示完全没有相关机制。表格用于比较研究重点，并不以功能数量证明创新性。综上，本研究真正希望填补的 Research Gap 是：
在端侧负责主动通信、云端负责高质量知识生产，且双方知识状态无法完全一致的条件下，如何以有限的记忆代理支持低成本、高质量的长期记忆构建？

1. 核心科学问题（Research Gap）
5.1 Asymmetric Intelligence
Edge
掌握当前观测

完整的当前视觉信息

受限的智能

小模型、小记忆、小算力

负责通信决策

Cloud
掌握历史知识

丰富的长期多模态记忆

更强的智能

大模型与丰富计算资源

负责知识生产

Communication Authority ≠ Knowledge Authority
通信决策权与知识生产能力分离

这种不对称意味着：

- 云端了解自己的记忆，但看不到尚未上传的观测。
- 端侧拥有当前观测，却不了解云端完整记忆。
- 端侧知道自己发送过什么，但未必知道云端理解出了什么。
第三点是本研究区别于普通数据去重、缓存摘要和接收方状态镜像的重要依据。
5.2 示例：为什么简单的本地记忆不够？

Observation 1

Small VLM：桌上有一个黑色电子设备。

Large VLM：桌上有一个无线充电器。

Observation 2

Small VLM：桌上有一个无线充电器。

根据之前的本地摘要，可能被视为新增知识。

Without Cloud Feedback

端侧可能重复上传，以便云端识别该物体。

With Cloud Feedback

端侧知道云端已识别该设备。在能够确定实体一致、属性未变化且不存在新事件的情况下，可以避免重复上传。
用于解释研究假设的示例，并非实际模型实验结果。
注意，这里并不是说只要云端记忆中出现过无线充电器，就永远不需要上传相关视频。

如果它的位置发生变化，或者用户对其进行了新的操作，仍然可能产生新的经历知识。

因此，本研究中的语义冗余必须具有实体、状态和时间范围，而不是单纯的文本相似度。
5.3 Core Insight
通信价值是接收方记忆的条件函数，而不是当前观测的固定属性。

同一段视频在不同云端知识状态下，可能具有完全不同的上传价值。

与此同时，云端通过通信获得的知识，又可以用于改善端侧未来的通信决策。

这是整个 Memory–Communication Co-design 的理论出发点。

1. 研究目标与 Research Questions
总体目标：

在有限端侧存储及计算资源下，通过主动视频通信与选择性知识反馈，以尽可能低的总通信成本构建高质量云端长期记忆。

具体分为三个彼此关联的研究问题。
RQ1：Memory-conditioned Communication
What should the edge communicate?

如何判断当前观测相对于云端已有记忆的新增价值？

需要解决：

- 语义重复与真正的新事件之间的区别。
- 当前观测与历史状态之间的变化。
- 端侧有限语义理解与云端丰富知识之间的匹配。
RQ2：Communication-oriented Memory
What should the edge remember?

如何在有限的端侧记忆容量下，保留最有助于未来通信决策的云端知识？

端侧记忆并不负责复杂问答，因此没有必要尽可能重建完整的 Cloud Memory。

它应该最大化对未来通信的帮助。
RQ3：Memory–Communication Co-design
What knowledge should the cloud return to the edge?

云端应该反馈哪些知识，以及多久反馈一次，才能使反馈产生的通信收益超过其自身开销？

这三个 RQ 不是三套独立方法，而是同一个闭环优化问题的三个组成部分。

1. 系统架构与技术路线（Methodology）
7.1 Overall Architecture

证据上传

知识反馈

拟议系统架构。端侧负责信息选择，云端负责知识生产，云端知识反过来指导后续通信。
系统沿用你的原始工作流程：

视频持续进入端侧，每积累一个 Video Block，Small VLM 提取其语义信息并与端侧 Compressed Memory 比较。如果存在值得保存的新增知识，则将相应视频上传云端；否则释放本地视频。云端利用 Large VLM 进一步解析收到的证据并更新 Main Memory Bank，再通过低成本知识同步改善端侧后续通信决策。

这里不需要强制等待缓存即将淘汰。
7.2 Module I：Lightweight Semantic Extraction
设第 \(t\) 个视频块为：
\[
B_t=\{x_{t,1},\ldots,x_{t,L}\}.
\]

端侧 Small VLM 将其转化为紧凑语义表示：
\[
z_t^e=f_e(B_t).
\]

初期可以采用结构化文本表示，包括：
信息类型 示例
Entity 用户、桌子、钥匙
Attribute 颜色、类别、身份
State 钥匙位于桌面
Event 用户将钥匙放在桌上
Temporal information 时间戳与事件区间

这里推荐区分两类记忆：

- Semantic Memory：相对稳定的环境知识、物体属性、实体关系。
- Episodic Memory：具有具体时间和上下文的独立事件。
因为两次视觉上完全相似的事件，也可能是两个不同的历史事实。
7.3 Module II：Memory-conditioned Offloading
设端侧压缩记忆为：
\[
M_t^e=\{m_1^e,\ldots,m_{K_t}^e\}.
\]

通过轻量检索获取与当前观测最相关的历史知识：
\[
\mathcal R_t=
\operatorname{Retrieve}(z_t^e,M_t^e,k).
\]

然后进行语义覆盖判断：
\[
s_t=
g_\theta(z_t^e,\mathcal R_t).
\]

其中 \(s_t\) 表示当前观测的语义信息已被历史记忆覆盖的程度。

第一阶段可以采用 Training-free 方法，包括向量检索、实体匹配、结构化属性比较以及轻量级语义蕴含模型。

例如：
云端已有知识 当前观测 判断
办公室有一张木桌 同一张木桌仍然存在 重复知识
钥匙在桌上 钥匙在抽屉里 状态变化
用户上午进入办公室 用户下午再次进入 独立事件
用户拿着一个物体 用户拿着一把钥匙 新增属性

但最终的上传决策不能仅仅根据语义相似度，而应当与云端记忆的实际增益关联。
7.4 Module III：Cloud Memory Construction
对于上传的视频块，云端通过 Large VLM 进行更丰富的理解：
\[
z_t^c=f_c(B_t,M_t^c).
\]

随后更新云端主记忆：
\[
M_{t+1}^c=
\mathcal U(M_t^c,z_t^c).
\]

云端记忆可以采用结构化知识图、事件日志、文本描述和原始视觉证据索引等形式。

但第一篇论文不应将复杂云端记忆结构作为创新点。

建议使用固定的 Cloud Memory Pipeline，并在各个对比方法之间共享，从而保证性能差异主要来自通信策略与端侧记忆设计。
7.5 Module IV：Decision-oriented Edge Memory
这是我建议重点投入的核心算法模块。

传统记忆压缩直接将云端记忆缩减为端侧能够存储的表示：
\[
M_t^e=\phi(M_t^c).
\]

但这种设计可能存在一个问题：云端知识虽然更加丰富，却未必能够被端侧 Small VLM 有效匹配。

例如，云端保存了精确的设备名称和复杂语义关系，而端侧 Small VLM 只能提取粗粒度的描述。

因此，端侧代理不应该只是简单缩短云端文本，而应该维护一种端侧可匹配、云端已确认的语义覆盖表示。

候选记忆条目为：
\[
m_i^e=
(k_i^e,F_i^c,\Omega_i,v_i).
\]

字段 含义
\(k_i^e\) 端侧能够识别和匹配的语义索引
\(F_i^c\) 云端已经记录的相关知识
\(\Omega_i\) 知识覆盖范围、实体身份及时间范围
\(v_i\) 记忆版本与同步状态

这样，端侧记忆同时承担两项功能：

一是能够被弱模型产生的语义表示检索；二是能够反映云端实际掌握的知识。
Candidate Edge Memory Entry
Edge-observable semantic key黑色电子设备 / 充电设备 / 办公桌左侧

Cloud-recorded knowledge无线充电器、黑色圆盘、位于显示器左侧

Coverage scope物体身份与稳定属性；位置带时间戳；不覆盖未来发生的使用事件。

示例性数据结构，不代表已经实现的算法。
这种面向端侧可识别语义与云端知识之间的映射，比普通的云端摘要压缩更能体现大小模型智能不对称带来的特殊技术需求。

1. 数学建模（Problem Formulation）
8.1 System Model
给定连续的视频流：
\[
\mathcal X=\{B_1,B_2,\ldots,B_T\}.
\]

定义：
符号 含义
\(B_t\) 当前视频块
\(f_e,f_c\) 端侧和云端 VLM
\(M_t^e,M_t^c\) 端侧压缩记忆、云端主记忆
\(a_t\in\{0,1\}\) 是否上传当前视频
\(u_t\) 上行通信成本
\(d_t\) 下行知识反馈成本
\(K_m\) 端侧语义记忆容量
\(K_b\) 端侧视频缓存容量
\(K_e\) 端侧计算预算

云端记忆演化：
\[
M_{t+1}^c=
\begin{cases}
\mathcal U(M_t^c,f_c(B_t,M_t^c)),
&a_t=1,\\
M_t^c,&a_t=0.
\end{cases}
\]

云端通过反馈策略产生紧凑知识：
\[
S_t=\sigma(M_{t+1}^c,M_t^e).
\]

端侧更新记忆代理：
\[
M_{t+1}^e=
\mathcal A(M_t^e,S_t).
\]

在实际实现中，端侧也可以先记录已上传视频的本地摘要，但需要区分本地推测与云端已经确认接收、记录的信息。
8.2 Memory Utility
设未来任务来自一个任务分布：
\[
q\sim\mathcal Q.
\]

云端长期记忆的效用定义为：
\[
U(M^c)=
\mathbb E_{q\sim\mathcal Q}
\left[
R(F_c(q,M^c),y_q)
\right].
\]

其中 \(R\) 表示下游任务评价函数，\(y_q\) 为任务真实答案。

需要明确：

具体未来问题在采集阶段不可见，但研究可以利用训练数据建立任务分布，并在独立测试问题上评价。

不能假设一个有限通信系统能够保证回答任意未来问题。
8.3 Conditional Communication Utility
理想的上传价值为：
\[
\boxed{
V_t^c=
U(\mathcal U(M_t^c,f_c(B_t,M_t^c)))
-U(M_t^c)
}
\]

与传统仅依据观测本身的信息量进行选择不同，该值依赖于当前云端知识状态。

例如，重复上传已经完整记录的静态属性，其边际价值可能接近零；上传新的独立事件则可能具有较高价值。

然而，端侧无法直接计算 \(V_t^c\)。

因此，通过端侧代理进行估计：
\[
\widehat V_t^e=
g_\theta(f_e(B_t),M_t^e).
\]

得到实际通信策略：
\[
a_t=
\mathbb 1[
\widehat V_t^e>\lambda u_t
].
\]

其中 \(\lambda\) 控制记忆效用与通信成本之间的权衡。
8.4 Asymmetric Communication Decision Distortion
定义理想单步参考决策：
\[
a_t^*=
\mathbb 1[
V_t^c>\lambda u_t
].
\]

端侧的决策损失可表示为：
\[
\boxed{
D_t=
|V_t^c-\lambda u_t|
\cdot
\mathbb 1[a_t\neq a_t^*]
}
\]

这个定义具有直接的物理意义。

如果端侧与理想参考策略作出了不同决策，则损失等于该错误决策在当前效用—成本目标下产生的代价。

与普通记忆重建损失相比，它直接衡量记忆表示对通信决策的影响。

可以进一步将错误分为两类：
\[
D_t=
\begin{cases}
\lambda u_t-V_t^c,
&a_t=1,\ a_t^*=0,\\
V_t^c-\lambda u_t,
&a_t=0,\ a_t^*=1,\\
0,&a_t=a_t^*.
\end{cases}
\]

前者表示不必要的通信，后者表示有价值证据的损失。

这里的 \(a_t^*\) 是离线单步参考策略，而不是长期系统的全局最优策略。长期效用还需要通过完整流式实验进行验证。
8.5 Decision-preserving Memory Compression
因此，端侧记忆压缩目标可以从传统的：
\[
\min_\phi D(M_t^c,\phi(M_t^c))
\]

转变为：
\[
\boxed{
\begin{aligned}
\min_{\phi,\theta}\quad
&\mathbb E\left[\sum_{t=1}^{T}D_t\right]\\
\text{s.t.}\quad
&\operatorname{Size}(M_t^e)\leq K_m.
\end{aligned}
}
\]

这个目标不要求端侧记忆与云端记忆内容相似，而要求它们在有限资源条件下支持尽可能一致的高效通信决策。
8.6 Communication Value of Memory
对于一个候选端侧知识条目 \(m\)，定义它在未来一段运行期间产生的通信收益：
\[
S(m)=
\mathbb E\left[
\sum_{t=1}^{H}
\left(
u_ta_t^{-m}-u_ta_t^{+m}
\right)
\right].
\]

其中：

\(a_t^{-m}\) 表示没有该知识条目时的通信决策；

\(a_t^{+m}\) 表示包含该知识条目时的通信决策。

在维持相同记忆质量的前提下，知识反馈的净收益为：
\[
G(m)=S(m)-C_{\mathrm{sync}}(m).
\]

这意味着云端记忆中的每项知识可能具有两种不同的价值。
Memory Utility vs. Communication Utility
假设性示例，用于说明不同记忆优化目标。办公室固定布局
QA Value

Comm. Value

常见物体及稳定属性
QA Value

Comm. Value

昨日发生的重要会议
QA Value

Comm. Value

一次独特的历史事件
QA Value

Comm. Value

数值仅表示可能存在的相对价值差异，非实验测量结果。
云端应该保留对未来任务有价值的知识。

端侧则应优先保留能够改善未来通信决策的知识。

这种价值函数的差异，是本研究需要首先验证的基本现象。
8.7 Unified Optimization Objective
最终将通信策略、记忆表示及知识同步联合优化：
\[
\boxed{
\begin{aligned}
\min_{\pi,\phi,\sigma}\quad
&\mathbb E\left[
\sum_{t=1}^{T}
(\lambda_u a_tu_t+\lambda_d d_t)
\right]\\
\text{s.t.}\quad
&U(M_T^c)\geq U_{\min},\\
&\operatorname{Size}(M_t^e)\leq K_m,\quad\forall t,\\
&\operatorname{Size}(\mathcal B_t)\leq K_b,\quad\forall t,\\
&\sum_{t=1}^{T}C_e(t)\leq K_e.
\end{aligned}
}
\]

其中：

- \(\pi\)：端侧主动通信策略；
- \(\phi\)：面向通信决策的记忆压缩策略；
- \(\sigma\)：云端知识反馈策略。
权重 \(\lambda_u,\lambda_d\) 用来表示上下行通信的不同成本。在移动设备上，上行与下行可能具有不同的带宽、能耗和价格，因此不一定需要对称处理。

1. 预期创新点（Contributions）
我建议将创新点集中为三个，而不是把四五个系统模块分别声称为创新。
Contribution 1 — Problem FormulationCommunication under Asymmetric Intelligence
提出并研究端云智能不对称下的长期记忆构建问题。端侧控制原始证据传输，但无法完整重建云端从证据中获得的知识。

创新依据： 通信决策需要处理的不仅是观测冗余，还包括不同模型之间的知识状态不一致。

Contribution 2 — AlgorithmDecision-Preserving Memory
设计面向通信决策的端侧紧凑记忆，使其保留端侧可匹配的语义索引以及云端实际的知识覆盖范围。

创新依据： 记忆压缩目标从保存内容和问答能力，转变为保存主动通信决策能力。

Contribution 3 — System Co-designRemember to Communicate Less
联合设计主动证据上传与云端知识反馈，在保持长期记忆质量的同时降低双向通信开销。

创新依据： 根据知识对未来通信的长期收益决定端侧记忆选择与反馈，而非追求端云记忆内容完全一致。

这三个是拟议贡献，不是已经证明成立的贡献。

特别是第二项必须有实际算法和实验支持，否则第一项和第三项容易被认为只是现有系统机制的组合。

 1. 实验设计（Experimental Design）
10.1 实验总体原则
我建议不要直接实现整个复杂系统。

先证明 Research Gap 确实存在，再设计相应的算法。

实验应回答三个层次的问题：

1. Motivational Study

   云端记忆感知是否能够显著改善主动通信？
2. Algorithmic Study

   专门设计的端侧记忆是否优于普通记忆压缩？
3. System Evaluation

   节省的上传开销是否能够覆盖额外端侧计算及知识同步成本？

10.2 Motivational Study I：云端知识是否影响通信价值？
对于每个视频块，分别使用以下信息进行上传价值判断：
\[
V(B_t)
\]

\[
V(B_t\mid M_t^{\mathrm{local}})
\]

\[
V(B_t\mid M_t^c).
\]

比较不使用记忆、使用端侧本地记忆，以及理想情况下利用完整云端记忆的决策效果。

主要验证：

同一观测的通信价值是否随着云端知识积累发生显著变化？

如果完整 Cloud Memory 无法提供明显额外收益，那么整个研究方向的优化空间就很有限。
10.3 Motivational Study II：端云知识不对称是否真实存在？
对相同视频分别运行端侧和云端 VLM。
\[
z_t^e=f_e(B_t),
\qquad
z_t^c=f_c(B_t).
\]

通过人工标注或独立证据核验，分析：
分析指标 目的
Cloud-only Facts 云端能够可靠提取而端侧遗漏的事实
Edge-only Facts 端侧提取但云端未记录的事实
Contradictory Facts 大小模型理解不一致的内容
Communication Disagreement 知识差异导致的上传决策变化
Redundant Upload 因端侧不知道云端已有知识而发生的上传
Incorrect Discard 因端侧错误理解云端覆盖范围而产生的遗漏

实验不仅要证明大小模型能力不同，还必须证明这种差异会实际影响未来通信。
10.4 Motivational Study III：端侧记忆具有不同的效用
将云端知识按照不同标准进行选择：
Memory Selection 依据
Random 随机选择
Recency 最近产生的知识
Frequency 历史匹配频率
Semantic Diversity 语义多样性
QA-oriented 对未来问答的贡献
Communication-oriented 对未来通信决策的贡献

在相同记忆容量下评价各类端侧记忆代理的通信效果。

如果 Communication-oriented Memory 在相同问答质量下显著减少上传，就能为专门的记忆优化目标提供实证依据。
10.5 Baselines
完整系统至少需要比较以下方法。
Baseline 方法描述
Cloud-only 全部上传，云端统一处理
Edge-only 端侧独立理解与记忆
Fixed Sampling 固定频率抽帧上传
Visual Redundancy Filtering 根据视觉相似度过滤
Semantic Redundancy Filtering 根据本地语义历史去重
Summary-only 上传全部端侧语义摘要
Cloud-side Selection 上传廉价摘要，由云端主动选择是否请求视频
Muse-style 压缩记忆同步与按需视觉补充
Co-VStream 端侧压缩视觉特征与语义信息，云端构建记忆
Local Memory 端侧仅使用自己生成的历史摘要
Periodic Cloud Alignment 原始双层记忆架构，周期性反馈
Ours 面向通信决策的记忆及反馈优化
Full-information Oracle 完整信息条件下的离线参考策略

其中，Local Memory、Cloud-side Selection、Co-VStream 和 Periodic Cloud Alignment 是最重要的四个竞争方案。

它们分别检验：

是否需要云端知识反馈、是否需要端侧记忆代理、是否优于直接视频压缩，以及是否需要专门优化记忆表示。
10.6 数据集选择

EgoLife / EgoLifeQA — CVPR 2025

最推荐的应用数据集。包含长期第一视角生活记录及面向个人经历的问答任务，适合研究重复环境、状态变化和长期事件。

ML Anthology

Ego4D Episodic Memory

适合评价历史事件和物体证据的可获取性。其 NLQ、VQ 和 MQ 任务具有对应的视觉证据定位标注。

Ego4D

LVBench — ICCV 2025

用于长视频理解泛化实验，并支持与 Co-VStream 等系统比较。

开放获取计算机视觉基金会

建议优先选择 EgoLife，因为你的方法依赖于云端长期知识的重复利用。

普通长视频问答数据集未必具有足够的跨时间语义重复性，而日常生活视频能够更自然地体现记忆对未来通信的作用。

不过需要先测量真实的数据重复程度，不能预设 EgoLife 一定具有足够大的通信优化空间。
10.7 Evaluation Metrics
类别 指标
Memory Quality QA Accuracy、Event Recall、Evidence Coverage
Communication Uplink Bytes、Downlink Bytes、Total Bytes
Storage Edge Memory Footprint、Peak Buffer Usage
Computation FLOPs、Inference Latency、GPU/NPU Utilization
Energy 每小时采集与推理能耗、传输能耗
Decision Quality Redundant Upload Rate、Incorrect Discard Rate
Long-term Efficiency 累计通信量、同步收益、每小时资源消耗

核心评价应当为：
\[
\text{Communication Cost at Matched Memory Quality}
\]

以及：
\[
\text{Memory Quality at Matched Communication Budget}.
\]

仅仅报告减少了多少视频上传是不够的，因为直接丢弃大部分视频也能够获得很低的通信量。
10.8 预期实验图表
通信–记忆质量
相同通信预算下，是否构建更好的记忆？

端侧记忆–通信
相同记忆质量下，增加端侧记忆能节省多少通信？

长期累计通信
知识积累能否降低长期通信增长速率？

知识反馈收益
同步过多与同步过少之间是否存在最优区域？

Baseline / Uplink

Candidate / Feedback

全部为待验证的研究假设示意，非真实实验曲线。每组实验需要控制其他资源预算及记忆质量。
11. 消融实验（Ablation Study）
实验变体 移除或替换的机制 验证目标
w/o Memory 不使用端侧语义记忆 记忆感知通信的价值
w/o Cloud Feedback 仅使用本地摘要 云端知识反馈的必要性
w/o Edge-compatible Keys 直接保存云端摘要 跨模型语义对齐的价值
w/o Decision-oriented Compression 普通记忆压缩 通信导向记忆选择的必要性
w/o Temporal Scope 不区分事件时间 时间语义对避免错误去重的价值
w/o Feedback Optimization 固定周期同步 知识反馈优化的收益

还需要研究不同大小模型组合：
\[
(f_e^{\mathrm{small}},f_c^{\mathrm{large}})
\]

\[
(f_e^{\mathrm{medium}},f_c^{\mathrm{large}})
\]

\[
(f_e^{\mathrm{large}},f_c^{\mathrm{large}}).
\]

如果云端知识反馈的收益随着端云模型能力差距增大而发生系统性变化，就能进一步说明 Asymmetric Intelligence 不是单纯的论文叙事，而是真实影响系统性能的变量。

 1. 可行性分析与潜在风险
12.1 风险一：本地记忆已经足够
这是整个研究最需要优先验证的问题。

如果端侧只维护自己上传过的视频摘要，就可以达到相同的通信效率，那么 Cloud Memory Alignment 的必要性将明显下降。

应当通过 Local Memory 与 Cloud Feedback 的严格对比判断，而不能预先假设云端反馈一定有帮助。
12.2 风险二：云端反馈的知识无法被小模型利用
即使云端能够提取更丰富的知识，如果端侧无法识别相应语义，那么这些知识也不能指导通信。

这正是为什么需要 Edge-compatible Memory Representation，而不是直接将云端文本压缩后反馈。
12.3 风险三：每个视频块运行 Small VLM 的开销过高
假设每 5 秒形成一个 Block，则每小时产生：
\[
3600/5=720
\]

次潜在端侧推理。

如果一次推理需要较长时间或大量能耗，那么节省的通信资源可能不足以抵偿额外计算。

需要对不同 Block Size、视频采样率、模型尺寸和端侧硬件进行实测。
12.4 风险四：高语义重复性不等于低记忆价值
重复发生的事件可能具有独立的时间意义。

因此，不能使用静态文本相似度简单删除所有重复观测。记忆代理必须明确其覆盖范围，特别是实体身份、状态变化和事件发生时间。
12.5 风险五：知识反馈没有净通信收益
云端反馈可能减少上行上传，但同时增加下行通信及本地存储和检索开销。

实际收益条件应为：
\[
\lambda_u\Delta C_{\mathrm{up}}
>
\lambda_d C_{\mathrm{feedback}}
+\lambda_e\Delta C_{\mathrm{edge}}.
\]

其中各成本通过适当权重转换至统一的资源目标，并且要求下游记忆质量不下降。

因此，本研究可能存在明确的适用区域，而不是对所有通信环境都有效。

1. 研究计划（Research Roadmap）
下面给出一个建议性的六个月研究计划，具体周期应根据数据规模、模型推理资源及硬件条件调整。
拟议研究路线图。
阶段 核心任务 阶段性成果
第一阶段 相关工作与基础系统搭建 问题定义、数据处理 Pipeline
第二阶段 端云知识差异与通信价值实验 研究 Motivation 的实证依据
第三阶段 端侧记忆表示与选择算法 Decision-oriented Memory
第四阶段 主动上传与知识反馈联合优化 完整系统原型
第五阶段 多数据集、多资源预算实验 性能曲线、消融与硬件评价
第六阶段 论文整理与实验完善 研究论文及可复现实验代码

2. 预期论文结构
Section 内容
3. Introduction 有限资源下主动通信的必要性、智能不对称及核心洞见
4. Related Work 端云视频理解、记忆辅助通信与知识同步
5. Empirical Motivation 云端知识如何影响端侧通信决策
6. Problem Formulation 条件通信效用与不对称决策损失
7. Method 记忆感知卸载、通信导向记忆、知识反馈
8. Experiments 通信–记忆质量、资源开销、消融实验
9. Discussion 适用范围、知识不对称及优化边界
10. Conclusion 记忆与通信协同优化

11. 创新性是否足以支撑一篇论文？
目前我认为可以区分三个层次。
层次 评价
Problem 有比较明确的差异化研究问题
Architecture 合理，但架构本身不足以证明强创新
Algorithm 有明确切入点，尚需设计及实证验证

如果按照最初的方案，仅仅使用小 VLM 生成摘要、与历史记忆比较、选择性上传和周期性同步，我认为更接近一个合理的系统原型。

但如果能够进一步证明以下三个研究假设，那么论文的贡献就会明显增强：

Hypothesis 1： 云端从历史视频中获得的额外知识，能够显著改善端侧未来的主动通信决策。

Hypothesis 2： 面向通信决策优化的端侧记忆，比普通的语义记忆压缩更有效率。

Hypothesis 3： 少量云端知识反馈能够在长期运行中节省更多上行通信，并在计入计算与存储成本后仍然具有系统收益。

这三个假设分别对应 Motivation、Algorithm 和 System Contribution。

本次开题参考了重新检索的 Muse、Co-VStream、CST-VIoT 正文以及 MemoVAD、KDC 等工作的公开材料。当前尚未进行实际模型实验或穷尽性查新，因此不能保证首次提出或顶会录用。特别是接收方状态感知通信与知识库协同更新，需要在正式投稿前进一步进行严格比较。

 1. 开题核心 Story 总结
BackgroundContinuous Multimodal Intelligence

持续观测、长期记忆与未来推理

Resource Constraints

端侧有限存储、计算和通信

Proactive Communication

端侧必须主动选择值得上传的观测

Asymmetric Intelligence

端侧知道自己发送了什么，却不完全知道云端学到了什么

Decision-Oriented Memory

维护足以支持未来通信决策的紧凑云端知识代理

Memory–Communication Co-design

知识指导通信，通信产生知识

Research ObjectiveRemember More, Communicate Less.

如果用一句话概括整个开题，我建议采用：
In resource-constrained edge–cloud intelligence, memory should not merely be the outcome of communication; it should also determine what needs to be communicated next.

在资源受限的端云智能系统中，记忆不应仅仅是通信的结果，还应该成为决定下一次通信内容的依据。

我认为这个开题最大的优势在于，它保留了你最开始设计的系统架构，并从端云资源不对称与知识不对称中推导出其存在的理由。

接下来真正需要投入的不是再寻找新的概念，而是验证云端知识反馈的实际收益，并围绕 Decision-Oriented Memory 设计一个足够扎实的核心算法。
