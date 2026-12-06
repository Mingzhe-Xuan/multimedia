# 公开 benchmark 的联合记忆回放

本试验检验已传到云端、暂时读不清的文字能否触发后续更清晰的同轨迹观测。边缘在降采样画面中找文字框，用重叠与外观关联相邻检测，并提供原图局部裁剪。云端只对已经上传的裁剪作完整 OCR，以低识别置信度触发带轨迹范围与期限的补证请求，以高置信度结果确认文字。复用 [因果回放器](../joint_memory_pilot/replay.py) 的时间、缓存、通信预算和两方向应用层计量。

## 输入与固定划分

- EgoTextVQA 选 Indoor 的书籍类和 Outdoor 的描述类，保持官方提问时刻。VidText 选带显式时间区间的 LocalOCR，固定在区间结束四秒后提出问题。问题、答案和标注区间均不进入提前上传策略。按需拉取收到问题后才可使用问句和其中的时间区间。视频来自 [EgoTextVQA](https://huggingface.co/datasets/ShengZhou97/EgoTextVQA) 和 [VidText](https://huggingface.co/datasets/sy1998/VidText) 的作者发布。
- 按数据集、子集和视频标识的稳定哈希分为发现与确认，VidText 原始视频标识已检查无交叉。计划每个子集和划分六段。首轮校验通过 25/36 段，网络断流或文件与固定发布索引不符的 11 段单独记在 `selection.json`。不补选替代视频。已下载发现集有 5 段 EgoTextVQA-Outdoor、5 段 VidText，确认集有 10 段 EgoTextVQA 和 5 段 VidText。

## 比较与指标

读取文字来自同一个冻结 OCR 引擎。对照包括均匀上传、端侧画质排序、低分辨率端侧 OCR、新增原图端侧 OCR、查询后拉取，以及接收方覆盖和仅由端侧发起后续跟进。查询拉取可使用缓存里已有的观测，并获得实际请求时刻之外至多五秒的处理窗口。原图端侧对照预先核验所有候选，提供较强的计算上界。

首轮用 0.5 秒采样、384 和 640 像素的端侧检测比较观察和发送的瓶颈。第二轮在打开确认集前固定为 640 像素、0.25 秒采样、0.25 秒上行时隙，保留两个画质阈值、两档速率、两档缓存和三个下行延迟，加入请求优先及对称的本地跟进排序。记录所有配置。速率上限是双向 1,200 或 3,600 字节每秒，预算按五秒分配。

评价单位是答案字符串是否留存在提问可用的 OCR 记录。VidText 另要求捕获时间落在查询所指区间。全候选上界对每个检测都做原图核验，用来检查选片或通信改进还能带来多少。该读出目前度量文字证据可用性。官方问答、精度和真机耗时需要独立评价。

## 首轮发现与确认结果

首轮 0.5 秒采样发现试验中，640 像素端侧检测使 VidText 上的需求首次完成闭环。在缓存 2 秒、双向上限 3,600 字节每秒和无额外下行延迟的条件下，C 在 8 次请求中匹配 2 次并核验完成 1 次。C 保留 8 个标注文字，强端侧对照保留 9 个。

密集采样在 10 段发现视频和 15 段独立确认视频上完成。表中固定使用 6 秒原始缓存、3,600 字节每秒、0.5 秒下行延迟和 0.78 核验阈值。字节为各组该划分内的双向总和。

| 验证集 | 全候选 OCR 上界 | 完整方案 | 最强文字保留对照 | 补证发出 / 匹配 / 完成 |
| --- | ---: | ---: | ---: | ---: |
| EgoTextVQA 10 段、24 道题 | 0 / 24 | 0 / 24，1,346,765 字节 | 各组为 0 / 24 | 262 / 55 / 10 |
| VidText 5 段、34 项参考文字 | 11 / 34 | 0 / 34，472,046 字节 | 查询拉取 9 / 34，71,226 字节 | 18 / 7 / 0 |

两种联合排序在发现与确认集的 24 个配置中，各自都没有得到高于该配置最强对照的文字保留数。EgoTextVQA 的上界使用完整答案字符串，其中一些答案含场景推理，不能由文字转录直接给出。低置信度所触发的补证可以得到另一条可读文字，也可能与后续问题无关。VidText 的固定配置中，按需拉取利用了该实验下仍可访问的最新缓存。当前试验能说明这些设置的限制，尚不能支持对公开 benchmark 整体问答精度的判断。

## 多事件候选 HERBench

HERBench Lite-v2 提供 68 段视频和 1,971 道多证据问答。实际核对到 1,823 道有可解析的时间标记，其中 1,159 道含至少三个不同标记。假设片尾提问、拉取延迟五秒，30 秒缓存下有 1,229 道标记全部过期，另有 400 道同时出现较早标记过期、后续标记仍在缓存、且前后时间允许先发反馈的条件。Temporal Shot Ordering 在 120 秒缓存下有 103/152 道满足后一条件。这是只读标注筛查，语义闭环和问答分数仍需回放。来源为 [HERBench Lite-v2](https://huggingface.co/datasets/DanBenAmi/HERBench)。

已按归档区间取得并解码一段 152.43 秒的 HD-EPIC 原始视频。它在 Lite-v2 中有 17 道题，其中 12 道有至少三个不同时间标记。该文件为 `HD_EPIC/P03/P03-20240217-152152.mp4`，对应 `videos/videos.tar.part.00` 的字节区间 `8151122432–8276083088`，包括两端。提取文件的 SHA-256 为 `0f38b2ae4d8e37cf7a8760f4b62e59da8dd7c9b848f6876679d4b9a7909d92bb`。

## 通用多事件回放协议

`event_data.py` 读取原始视频索引并关联标注。HERBench 以官方记录的片长作为查询时刻，这是本实验补充的在线协议。MemInStream 沿用官方查询时刻。初轮为 HERBench 11 段、270 问和 MemInStream 12 段、12 问。HERBench 以视频划分，HD-EPIC 三段分别来自 P01、P02 和 P03，电影视频按路径哈希固定划分。MemInStream 的三个较长前缀曾用于此前的原型检查，文中的长视频比较视为探索性诊断。[HERBench](https://huggingface.co/datasets/DanBenAmi/HERBench) · [MemInStream](https://github.com/HKUST-LongGroup/MemInStream)

`event_vision.py` 每两秒从真实流取一帧，从 84 像素输入提取端侧 DINOv2 特征，从实际发送的 JPEG 以 224 像素输入提取云侧特征。云端状态只由已抵达的观测更新；同一场景内出现明显变化或端云判断分歧时，可以请求后续稳定帧以核验状态。`run_events.py` 对比均匀上传、偏好最新帧、像素变化、端侧和高分辨率预读的新颖性策略、端侧自行跟进和云端覆盖确认。软排序给匹配需求加 0.12 分，优先保留即将到期的候选，重试间隔覆盖模拟往返时延。缓存为 12 或 30 秒，双向应用层速率上限为 1,400 或 2,800 字节/秒，按 20 秒窗口结算。真实 JPEG 及消息元数据计费。模拟上行为 2 秒，下行为 0 或 4 秒。DINOv2 以固定提交 `ed25f3a31f01632728cabb09d1542f84ab7b0056` 加载。[DINOv2-small](https://huggingface.co/facebook/dinov2-small)

历史缺口补传 `joint-backfill` 在云端看到同一场景中有明显差异的两个状态后，请求仍处于原始缓存中的中间时段。请求范围来自已经收到的帧，端侧匹配时要求帧落在范围内且未过期。回传帧与两侧已有状态都充分不同时关闭需求。`joint-backfill-always` 对有间隔的帧对一律请求，是该触发规则的消融。两个版本复用端侧主动上传和相同预算，并计入时间范围字段的实际通信开销。

证据评价以提问时已到云的帧为准。每帧最多命中一个标注区间，点标注允许正负 1 秒。保留结果包括命中标记数、完整覆盖的问题数、双向实际字节、下行申请与完成数。全采样证据上界计入全部查询前采样帧。按需拉取上界允许读取请求抵达时仍留在缓存中的全部查询前帧，忽略带宽和返回时延。

`shot_qa.py` 在提问后使用同一个冻结 TinyCLIP 从各策略留存的帧回答 HERBench Temporal Shot Ordering 原题。将原题的多个描述分别编码，按每个候选顺序寻找得分最高的严格递增帧匹配。排除选项只用发现集全前缀校准。`--action-only` 对 MemInStream 的 Sequential Action Integration 使用同一读出，要求各选项为相同动作的排列。近期 30 秒、全前缀和仅在标注区间中的帧是三个诊断输入。`event_qa.py` 另以冻结 SmolVLM-500M 比较九题的标注、均匀前缀、近期帧和纯文字输入。该小样本中，标注帧只答对 HERBench 的 1/6 和 MemInStream 的 1/3。TinyCLIP 以固定提交 `95ec8197b3f2fe7f747865c61ca556cf0768b2f7` 加载。[TinyCLIP](https://huggingface.co/wkcn/TinyCLIP-ViT-40M-32-Text-19M-LAION400M)

## 通用多事件回放结果

HERBench 七段初轮确认视频共 173 问、674 项标记。表中两档缓存都使用 2,800 字节/秒和 4 秒下行。按 30 秒缓存发现集证据提升选中的 `joint-transition` 在确认集未延续提升。12 秒缓存上的 `joint-disagreement-soft` 小幅增加覆盖，额外使用 977 字节，43 道顺序题准确数持平。

| 缓存 | 联合策略 | 标记召回 | 全证据覆盖 | 原题答对 |
| --- | --- | ---: | ---: | ---: |
| 12 秒 | `joint-disagreement-soft` | 418 / 674 | 49 / 173 | 32 / 43 |
| 12 秒 | `coverage` | 415 / 674 | 47 / 173 | 32 / 43 |
| 30 秒 | `joint-transition` | 375 / 674 | 32 / 173 | 23 / 43 |
| 30 秒 | `coverage` | 376 / 674 | 27 / 173 | 25 / 43 |
| 30 秒 | `pixel-change` | 394 / 674 | 30 / 173 | 18 / 43 |

在 43 道确认顺序题中，全前缀答对 30 道，近期 30 秒答对 14 道。仅提供标注区间帧时答对 19 道，有 23 道因可选帧不足而弃答。该读出下，保留全部帧与只保留标注帧都不构成问答得分上界。

在读出初轮确认问答分数前，冻结筛选得到的 12 秒设置，于下一批哈希排序的 6 段未查看视频上复验。该批有 160 道标注题和 635 项标记。`joint-disagreement-soft` 与 `coverage` 在六段视频中逐段持平，两组均留存 240/635 项标记，11 道原题具备完整证据。联合组发送 8 次需求，完成 0 次，开销为 2,414,383 字节，`coverage` 为 2,413,566 字节。两组在 52 道顺序题上每题预测相同，均答对 22 道。全前缀与近期 30 秒分别答对 18 和 8 道。因此，初轮的小幅证据差值没有复现。

补充的 `coverage-direct` 每收到一个新时刻的观测即确认覆盖，无需等待状态核验。固定配置下，它同样留存 240/635 项标记并答对 22/52，开销为 2,414,384 字节。原 `coverage` 组使用与联合组相同的核验过程，但仅发送覆盖确认。两个覆盖对照在复验中的结论一致。

MemInStream 的三段最长前缀为 630、630 和 1,195 秒。采用 12 秒缓存、2,800 字节/秒和 4 秒下行，在三个视频上 `joint-transition` 与 `uniform-latest` 均保留 12/12 项，按需拉取上界为 0/12。两段 630 秒视频的动作选项可用固定顺序读出，联合、`coverage` 和其他强对照均能答对 2/2；近期 30 秒为 0/2。第三段的选项是连续文字，未进入此动作排列读出。现有结果支持长视频中的主动留存，在完整问答中尚未获得可复现的双向增益。

MemInStream 的独立追加样本选取未参与前期回放、前缀至少 300 秒、原始选项可解析为相同动作排列的最前六个视频。视频按原题标识的 SHA-256 排序，已完整获取。六个前缀为 300、427、520、540、560 和 600 秒。两档缓存、2,800 字节/秒和 4 秒下行下，完全忽略拉取带宽与返回时延时，查询拉取仍无法访问任何标注区间（0/24）。近期 30 秒读出答对 1/6，全前缀为 4/6，标注区间帧为 6/6。

| 缓存 | 策略 | 标记召回 | 双向实际字节 | 原题答对 |
| --- | --- | ---: | ---: | ---: |
| 12 秒 | `joint-transition` | 23 / 24 | 7,743,556 | 4 / 6 |
| 12 秒 | `edge-followup-soft` | 24 / 24 | 7,770,738 | 4 / 6 |
| 12 秒 | `coverage-direct` | 23 / 24 | 7,679,216 | 4 / 6 |
| 30 秒 | `joint-transition` | 24 / 24 | 7,814,537 | 2 / 6 |
| 30 秒 | `coverage-direct` | 24 / 24 | 7,819,669 | 3 / 6 |

历史补传在发现集的两个零额外下行配置曾略超过强对照。HERBench 的 30 秒缓存、2,800 字节/秒下是 168 对 164 项，MemInStream 的 30 秒缓存、1,400 字节/秒下是 8 对 7 项。HERBench 追加复验同一配置为 253/635 项标记和 21/52 道顺序题，最强对照分别达到 262/635 和 25/52。使用 4 秒下行时，历史补传为 243/635 项标记和 17/52 道顺序题，最强对照分别达到 248/635 和 25/52。

MemInStream 的零额外下行复验为 22/24 对 23/24 项标记、2/6 对 3/6 道顺序题。4 秒下行、30 秒缓存时，六段视频的历史补传完成 13 次。移除全部 17 个因需求而发送的帧，23 项已保留标记的计数保持一致。新增帧满足了视觉状态的核验规则，最终问题所需的证据仍主要来自主动上行。这个删除诊断固定其余传输，用于检查证据独占性。取消需求后重新调度的结果须通过覆盖组对照判断。

## 完整实验前的假设验证与消融

每次扩大评测前，先在已开放的视频上检验原题可解性、采样可见性、通信与到期条件、目标可识别性以及回传证据的独立价值。调试时固定其他组件，逐题记录恢复的答案和新增错误。新增的 4 段 HERBench 及 12 段 MemInStream 原始视频留给之后的确认。

**采样与读出。** HERBench 开发集的三段电影视频有 25 道时序题和 100 项证据区间。每 2 秒实际取样命中 48 项，按每 2 秒内像素变化最大的时刻选帧命中 60 项，每秒与每 0.5 秒取样分别命中 96 项和 100 项。按标注区间中点从原视频精确取帧时，全部获得四段证据，冻结 TinyCLIP 时序读出答对 25/25。诊断使用标注提前提供图像，没有模拟在线选择。

**画质与通信。** 固定同一批每秒采到的标注帧，预览、中画质与高画质分别答对 13、21、21 道。中画质与高画质在 25 道题上的预测完全一致。三段视频的每秒预览平均实际为 449 字节/秒，含应用层图像头。每 0.5 秒预览为 895 字节/秒，已经超过 850 字节/秒的测试上限，尚未计入细节补传与下行。每秒预览的包频率仍需通过批发送验证。回放没有计入真实强 VLM 的推理时间。

**请求与调度。** 固定每两秒采样、30 秒缓存、850 字节/秒、4 秒下行和同一读出，对比各策略。表中删除匹配请求帧时保留其他传输；没有请求的端侧对照会重新调度。标注请求仅用于诊断，采用相同的实际字节、时隙和缓存限制。

| 开发诊断策略 | HERBench | MemInStream |
| --- | ---: | ---: |
| 仅端侧主动升级 | 12 / 25 | 3 / 6 |
| 仅云侧请求升级 | 11 / 25 | 2 / 6 |
| 联合，移除预览与细节差异评分 | 14 / 25 | 2 / 6 |
| 联合，保留差异评分 | 15 / 25 | 3 / 6 |
| 联合，固定传输后移除匹配请求帧 | 12 / 25 | 2 / 6 |
| 联合，允许标注给出需求目标 | 12 / 25 | 4 / 6 |
| 标注请求组，固定传输后移除匹配请求帧 | 14 / 25 | 2 / 6 |

MemInStream 的六道题在直接给出标注帧时得 6/6。包含模型评分的联合策略发出 404 次匹配回传，移除这些回传后，中高画质的独立标注覆盖由 23/24 降至 20/24，修正了 1 道题。标注请求组的回传修正了 2 道题。普通端侧主动升级与联合分别用 2,281,503 和 2,406,125 字节，问答准确数持平。对相同上限的比较需同时报告实际字节和消息数。

**云端是否能提出有效需求。** 在六段只显示已到达的短预览的人工式视觉盲审中，预先记录目标及待核验细节。第一组只有一个窗口含标注证据，因此又构造四个有可达标注机会和两个无该机会的窗口。按原标注时间严格匹配，四个有机会窗口中，视觉请求命中 0 个，像素变化对照命中 1 个。两段 MemInStream 的请求捕捉到同一动作的可辨认细节，捕获时间分别在标注结束后 1 秒和 2 秒。严格命中和动作内容一致性分别保留。此审阅用于核查前缀信息够不够，仍需对固定强云端 VLM 验证任务相关性和推理时延。

`progressive_features.py` 对同一已采样帧生成受字节上限约束的预览和中画质 WebP，并保留原高画质 JPEG。`progressive.py` 计量应用层消息和按到达时间保存唯一版本。`progressive_eval.py` 的差异评分使用发现集上的图像特征对，不接触问题或证据时段。`progressive_diagnostic.py` 为上表单独运行标注请求和固定传输删除。受控测试验证了原始缓存过期、逐窗计量以及改变未来仍未采集的画面不会改变已经发送的消息。

## 密集观察与低频交互的开发验证

`progressive_batch_eval.py` 在已开放的 3 段 HERBench 和 6 段 MemInStream 视频上验证可行性。端上每秒观察，合包后仍逐帧计图像字节与帧头。请求和覆盖记录各计 7 字节，同一反馈时刻可合为一条消息。采用 850 字节/秒、上行 2 秒传播及下行 4 秒传播。模型处理时延单独配置。未使用 16 段新确认视频。

| 只传预览 | 每帧一包的上行消息 | 每四秒合包的上行消息 | 两组的证据覆盖 | 两组的答题数 |
| --- | ---: | ---: | ---: | ---: |
| HERBench | 458 | 113 | 96 / 100 | 15 / 25 |
| MemInStream | 2,947 | 736 | 24 / 24 | 4 / 6 |

在 30 秒缓存和每四秒上行配置中，给云端每四秒反馈一次会使联合策略的总消息接近翻倍。改用每六秒上行、每十二秒反馈及 2 秒云端处理时延后，可与仅端策略的总消息数近似匹配。此时精确帧联合请求答对 HERBench 11/25 和 MemInStream 2/6，共发出 111 和 728 条消息，双向字节分别为 350,494 和 2,227,409。每四秒仅端主动升级分别用 113 和 736 条消息、379,185 和 2,415,716 字节，答对 15/25 和 3/6。最强的已测仅端或仅预览对照达到 17/25 和 4/6。此比较包含不同的上传时机，因此另保留每个设置内相同上行时隙的对照。

**请求时间范围。** 范围请求允许在目标之后 4 秒内选取仍未过期的相似帧。端侧用 DINOv2 特征比较，只对相似度至少 0.88 的帧响应，每条需求最多触发一次回传。12 秒缓存和 2 秒云端处理时延下，联合范围请求在 MemInStream 用替代帧履约 47 次，严格时间标注的中画质证据从 20/24 增至 22/24，两个版本均答对 2/6。用冻结的描述特异性读出时分别答对 2/6 与 3/6。回传增加了证据，问答结论对读出方式敏感。

**覆盖与需求消融。** 云只可为已收到且概念置信度足够的中画质帧确认覆盖。端收到记录后，仅对随后 8 秒内高度相似且变化不明显的视图抑制主动升级。与覆盖冲突的明确需求仍可升级。表中均使用每四秒上行、每四秒反馈机会及 30 秒缓存，采用原始冻结读出。

| 设置 | HERBench 答题数、双向消息 | MemInStream 答题数、双向消息 |
| --- | --- | --- |
| 仅端主动升级 | 15 / 25，113 | 3 / 6，736 |
| 仅端去重 | 15 / 25，113 | 3 / 6，736 |
| 仅云覆盖反馈加端主动升级 | 13 / 25，156 | 3 / 6，819 |
| 仅云需求反馈加端主动升级 | 14 / 25，221 | 3 / 6，1,458 |
| 覆盖和需求同时反馈 | 12 / 25，222 | 3 / 6，1,460 |

对相同传输做描述分数中心化的读出消融，只减少一帧对多个描述的共同匹配分量。该读出使 HERBench 的标注需求删除诊断从 13→16 变为 11→17，同配置下原图可见的仅端中画质对照达到 18/25。另做按视频留一的离线证据排序，使用开发标签训练时，端侧、云侧和融合分别命中 HERBench 的 21、15、20 项证据，每组均选择 72 帧。MemInStream 分别命中 19、21、21 项，三组选择 443 至 444 帧。当前排序和确认机制的增量不足以打开确认集。

**云端需求盲测。** `cloud_need_probe.py` 只给模型四张低画质候选的拼图。问题、答案和候选的标注在所有模型预测完成后才用于打分。六个冻结开发窗口中，有四个包含至少一个按严格时间标注可补的有效候选，两个没有此类候选。证据提示要求选出最能解决动作或物体状态不确定性的候选，外观提示仅关注模糊或细节不足。模型可选择弃权。校准将同尺寸纯灰图的选项分数从观测分数中减去。按最大视觉变化选择命中 1/4，在无机会的两个窗口均会发请求。

| 模型及提示 | 原分命中 | 校准后命中 | 校准后无机会误发 | 单窗口 CPU 中位处理时间 |
| --- | ---: | ---: | ---: | ---: |
| SmolVLM-256M，证据 | 0 / 4 | 0 / 4 | 1 / 2 | 21.27 秒 |
| SmolVLM-256M，外观 | 1 / 4 | 1 / 4 | 2 / 2 | 19.89 秒 |
| SmolVLM-500M，证据 | 0 / 4 | 0 / 4 | 2 / 2 | 24.32 秒 |
| SmolVLM-500M，外观 | 2 / 4 | 0 / 4 | 2 / 2 | 21.70 秒 |
| SmolVLM2-500M-Video，证据 | 0 / 4 | 1 / 4 | 1 / 2 | 17.29 秒 |
| SmolVLM2-500M-Video，外观 | 0 / 4 | 1 / 4 | 2 / 2 | 16.29 秒 |

三个模型的证据提示原分均在全部六个窗口选择弃权，校准后的证据提示也没有超过变化对照。前两个模型使用 3 个 CPU 线程，视频版使用 6 个线程。计时包含预览处理与单次模型前向，排除加载与空白校准。上文回放采用的 2 秒只用于时延敏感性测试。视频版使用 [SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) 发布版本 `4cde9d208e19519c36917aa170fffc7e381aa0ad`，除现有依赖外需要 `num2words==0.5.14`。

密集回放用 `run_events --stride 1 --features-only` 为限定的开发视频清单生成帧缓存索引。`progressive_batch_eval` 接收该索引和对应原题清单，`--training` 传入单独的训练索引，`--weights` 指向 TinyCLIP，`--cache` 指向已提取多画质表示的 `progressive_features` 缓存，`--output` 写出逐视频结果。`--packet-period 6 --feedback-period 12 --cloud-latency 2` 对应近似同消息数实验，`--raw-cache-seconds 12 --cloud-latency 2` 对应短缓存实验。盲测第一个参数为只含预览图和 `sealed.json` 的缓存目录，第二、第三个参数为本地模型目录和结果路径。`--device cuda` 用于 GPU 运行。

## 运行

依赖 PyAV、NumPy、ONNX Runtime、RapidOCR 1.4.4 及其依赖。在工作区根目录运行。

```powershell
$cache = 'docs/research/experiments/joint_memory_bench/cache'
python -B -m docs.research.experiments.joint_memory_bench.fetch "$cache/sample" --per-split 6
python -B -m docs.research.experiments.joint_memory_bench.run "$cache/sample/manifest.json" "$cache/discovery_dense.json" --split discovery --detector-size 640 --stride 0.25 --uplink-seconds 0.25
python -B -m docs.research.experiments.joint_memory_bench.run "$cache/sample/manifest.json" "$cache/holdout_dense.json" --split holdout --detector-size 640 --stride 0.25 --uplink-seconds 0.25
python -B -m docs.research.experiments.joint_memory_bench.screen_herbench "$cache/herbench_lite_v2.parquet"
```

多事件回放另需 PyTorch、Transformers、PyArrow 和模型配置/权重。HERBench 需要在缓存中预置 `herbench_lite_v2.parquet`、作者的 `herbench_video_metadata.json` 及包含 HD-EPIC 文件原始区间的 `herbench_sample/event_sources.json`。`fetch_herbench` 将同一哈希排序下的电影视频补入该索引。MemInStream 复用 [先前试验](../joint_memory_pilot/README.md) 已校验的视频和标注缓存。普通 Git 不包含这些文件或运行产物。

此次执行使用 Python 3.12、PyTorch 2.11.0 CPU、Transformers 4.57.3、PyAV 13.1.0、Pillow 11.1.0、NumPy 1.26.4 和 PyArrow 22.0.0。复验先运行 `fetch_herbench --count 14 --max-mib 60`，从新清单中取原 23 段清单之外的 6 段 HERBench，均作为 `holdout`。用相同 `run_events` 参数生成复验结果，`shot_qa` 传入 `--threshold 0.08` 固定首次发现集的阈值。

三个 HD-EPIC 源文件均来自 `videos/videos.tar.part.00`，文件字节区间包含两端。索引以 `source`（如 `HD_EPIC/P03/P03-20240217-152152.mp4`）、`local_video`、`sha256`、`range` 和 `split` 记录。

| 参与者及文件 | 字节区间 | SHA-256 | 划分 |
| --- | --- | --- | --- |
| P03-20240217-152152.mp4 | `8151122432–8276083088` | `0f38b2ae4d8e37cf7a8760f4b62e59da8dd7c9b848f6876679d4b9a7909d92bb` | `discovery` |
| P01-20240204-120411.mp4 | `3184948736–3433441825` | `e67c136cc0d7b34075eb33da1f0fa22e707d9f10b82e825d444decfeae195d6e` | `holdout` |
| P02-20240211-100250.mp4 | `5810279424–6001704470` | `c97641b41acd064c774777c81e3e52b4c97008d9c1b0bab7a65279524d8ad7a1` | `holdout` |

```powershell
python -B -m docs.research.experiments.joint_memory_bench.fetch_herbench $cache --count 8 --max-mib 60
python -B -m docs.research.experiments.joint_memory_bench.event_data "$cache/event_manifest_extended.json"
python -B -m docs.research.experiments.joint_memory_bench.run_events "$cache/event_manifest_extended.json" "$cache/event_shot_discovery.json" --weights "$cache/dinov2-small" --split discovery --dataset herbench
python -B -m docs.research.experiments.joint_memory_bench.run_events "$cache/event_manifest_extended.json" "$cache/event_shot_confirmation.json" --weights "$cache/dinov2-small" --split holdout --dataset herbench
python -B -m docs.research.experiments.joint_memory_bench.run_events "$cache/event_manifest_extended.json" "$cache/event_mem_confirmation.json" --weights "$cache/dinov2-small" --split holdout --dataset meminstream
python -B -m docs.research.experiments.joint_memory_bench.shot_qa "$cache/event_manifest_extended.json" "$cache/event_shot_discovery.json" "$cache/event_shot_confirmation.json" --weights "$cache/tinyclip-40m" --output "$cache/shot_qa.json"
python -B -m docs.research.experiments.joint_memory_bench.shot_qa "$cache/event_manifest_extended.json" "$cache/event_mem_confirmation.json" --weights "$cache/tinyclip-40m" --output "$cache/action_qa.json" --action-only
```
