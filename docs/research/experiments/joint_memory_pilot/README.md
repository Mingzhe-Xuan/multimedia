# 联合记忆初步实现与可行性检验

原型按离散时钟回放捕获、发送和接收。端侧先对画面提出候选，在原始缓存期限和共同的字节、消息上限内发送 JPEG 与描述符。云端只解析已经送达的 JPEG。覆盖记录允许端侧跳过没有新变化的重复观测。证据需求提升同一实体、同一次事件的匹配观测。需求到达、匹配和核验均有事件记录。全程按序列化的 JSON、长度字段和 JPEG 计量应用层开销。链路时延和发送机会由实验设定。

## 模块与复现

| 文件 | 输入与输出 |
| --- | --- |
| [replay.py](replay.py) | 输入逐时刻的候选、云侧核验器与回放配置。输出证据、事实、消息开销及时间线。A 只主动上传，B 增加覆盖，C 再增加云端需求。Local 用同样的覆盖反馈，并让端侧主动跟进自己已发送的开始信号。 |
| [fixture.py](fixture.py) · [run_fixture.py](run_fixture.py) | 渲染多工位视觉序列。端侧从低分辨率画面读取工位与阶段，云端从已传送画面读取更细的状态标记，独立真值用来评价工序结局。 |
| [fetch.py](fetch.py) · [run_video.py](run_video.py) | 从公开 MemInStream 归档按区间下载限定大小的小样本。真实回放用两个冻结模型解析原始视频。问答与证据区间只做评价和抽样，线上策略不访问标注。 |
| [run_bridge.py](run_bridge.py) | 将真实机器人片段回放为并发相机流，测量能否确认抽屉打开。加入低分辨率与原图端侧颜色检测对照。 |
| [download_models.py](download_models.py) | 将公开权重下载到忽略的缓存目录，校验字节区间和官方 SHA-256。 |

在工作区根目录运行。下载物、模型和回放日志放到本模块的 `cache/`。受控序列依赖 Pillow，真实视频额外依赖 PyAV、PyTorch、Transformers 与 NumPy。

```powershell
python -B -m docs.research.experiments.joint_memory_pilot.run_fixture --seeds 12
python -B -m docs.research.experiments.joint_memory_pilot.run_fixture --heldout --seeds 16
```

## 受控视觉扫描和留出实验

先用种子 0–11 探索 48 组「竞争工位数、缓存期限、反馈延迟」。再用独立种子 10000–10015 重跑五种配置。每种配置有 80 个真实状态码对应的预期结果，且各策略共用 62,000 字节及 80 条消息的每轨迹上限。下表的时长单位均为模拟时刻。正确补全要求云端从收到的画面确认同一工位、同一事件的准确结局。

| 竞争工位 / 缓存 / 反馈延迟 | A | B | Local | 早拉取 | 晚拉取 | C | Local / C 双向字节 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 / 3 / 0 | 80 | 80 | 80 | 49 | 0 | 80 | 620,059 / 602,355 |
| 1 / 3 / 2 | 36 | 36 | 36 | 0 | 0 | 68 | 982,187 / 983,855 |
| 3 / 3 / 0 | 6 | 0 | 49 | 59 | 0 | 68 | 987,039 / 978,860 |
| 3 / 3 / 10 | 6 | 0 | 49 | 0 | 0 | 0 | 987,039 / 983,528 |
| 3 / 9 / 10 | 7 | 9 | 9 | 0 | 0 | 48 | 987,404 / 980,354 |

拉取组在每轮的第 11 或 15 个时刻才得到查询，获得正确工位和事件编号，但仍须经过下行时隙与传输延迟。每轮的结局出现在时刻 7–10。3 / 3 / 0 条件下，早拉取得到 59/80，仅用 102,466 双向字节，呈现了较强的低流量工作点。相同缓存与时延下，C 得到 68/80，Local 得到 49/80，C 比 Local 少用约 0.8% 字节。晚拉取遇到已经过期的结局。反馈延迟从 0 增到 10 时，C 从 68/80 降到 0/80，延长缓存后回升到 48/80。这些数字来自渲染画面，实际设备时延与功耗仍需另测。

另在一对最小回放中固定端侧观测、发送机会和预算，仅让云端已有记录留下不同的证据缺口。C 随缺口从左侧候选改选右侧，边缘主动组两次都选左侧。此检查验证协议能利用接收方状态，缺口由测试设定。

## 真实固定视角片段

复用 Berkeley 项目页公开的 12 段机器人演示，每条回放将抽屉、已见抓放和未见抓放各一段作为三个并发相机流，重新排列相机并加入启动错峰。GCBC 与 DDPM 六段用于探索，ACT 与 CRL 另外六段用于预留。每组 48 条回放由六段原视频重组，包含两条独立目标视频。目标片段的可核验时刻由人工在回放前标记。固定视角下，云端用 JPEG 识别抽屉与打开状态，端侧通用选择使用低分辨率变化，颜色对照额外使用任务已知时可运行的本地图像判别。来源为 [BridgeData V2 公开项目演示](https://rail-berkeley.github.io/bridgedata/#evaluations-of-offline-learning-methods)。

| 预留配置（上限字节 / 缓存步长 / 反馈时延步长） | A | B | Local | 低分辨率颜色对照最高 | 原图颜色过滤 | C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42,000 / 2 / 4 | 0 | 0 | 0 | 24 | 48 | 0 |
| 66,000 / 2 / 4 | 6 | 6 | 20 | 24 | 48 | 24 |
| 90,000 / 2 / 0 | 24 | 24 | 20 | 24 | 48 | 24 |
| 90,000 / 2 / 4 | 24 | 24 | 20 | 24 | 48 | 40 |
| 90,000 / 5 / 4 | 0 | 0 | 0 | 24 | 48 | 0 |

每步 0.5 秒。90,000 / 2 / 4 条件在探索中是 C 44/48、低分辨率颜色对照最高 36/48，预留回放保留了该差距。实际流量为 C 3,409,080 字节，原图颜色过滤 1,474,716 字节。抽屉打开后状态持久，且端侧可用廉价规则直接核验，因此该任务缺少采用联合记忆的必要性。即时反馈和更长缓存也未提高本回放的 C 得分。当前调度会较早用掉有限预算，反馈的时效需要与证据出现时间和剩余发送额度一起判断。完整 18 组数据由命令写入缓存。

```powershell
$cache = 'docs/research/experiments/joint_memory_pilot/cache'
$clips = Join-Path $cache 'bridge'
New-Item -ItemType Directory -Path $clips -Force | Out-Null
foreach ($task in @('drawer', 'pnp', 'unseen_pnp')) {
    foreach ($policy in @('gcbc', 'ddpm', 'act', 'crl')) {
        $status = if ($task -eq 'unseen_pnp' -and $policy -eq 'ddpm') { 'fail' } else { 'success' }
        $base = 'https://rail-berkeley.github.io/bridgedata/videos_2x'
        curl.exe -fLsS "$base/$task/${policy}_${status}.mp4" -o "$clips/${task}_${policy}_${status}.mp4"
    }
}
python -B -m docs.research.experiments.joint_memory_pilot.run_bridge $clips "$cache/bridge_discovery.json" --split discovery
python -B -m docs.research.experiments.joint_memory_pilot.run_bridge $clips "$cache/bridge_holdout.json" --split holdout
```

## MemInStream 冻结模型回放

探索视频和预留视频按视频路径的哈希划分，排除已经用于 HBF 样本检查的八段。抽取了五段探索视频和四段预留视频，每六秒取一帧，从原始视频因果回放至提问时刻。运行 [SmolVLM-256M](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) 与 [SmolVLM-500M](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) 的 Instruct 权重，前者看降采样画面，后者只看发送到达的 JPEG。标注证据捕获区间是评价单位，任一到达帧与该区间重叠视为保留。该口径不涉及问答推理。数据来源为 [MemInStream 官方标注](https://github.com/HKUST-LongGroup/MemInStream#annotation-structure)。

| 划分 | 证据区间 | 全量抽帧可达 | 提问后仍在缓存的上界 | A、B、Local、C 各保留 | 云端提出需求 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 探索 5 段 | 12 | 11 | 5 | 4 | 0 |
| 预留 4 段 | 14 | 10 | 6 | 4 | 0 |

缓存上界假设下行耗时一个采样步，以请求可达时仍在缓存的抽样画面计算，忽略发送排队和上行预算。冻结模型共处理 245 帧端侧图像，只有 6 帧被判为活动开始。云端对 89 个送达的唯一图像执行核验，没有判出可发需求的活动开端。C 总计保留 8/26 个区间，与端侧主动组持平，并多发送 4,998 字节覆盖消息。该小样本说明通用单帧提示无法使需求闭环启动，现阶段不能据此估计完整机制在开放视频上的收益。

小样本下载命令见 [fetch.py](fetch.py)，传入 [HBF 审计使用的标注](../hbf_pilot/README.md#复现)及官方归档地址，分别用 `--partition discovery` 和 `--partition holdout` 写到缓存子目录。模型复现固定到此次使用的提交。

```powershell
$cache = 'docs/research/experiments/joint_memory_pilot/cache'
python -B -m docs.research.experiments.joint_memory_pilot.download_models "$cache/models" SmolVLM-256M-Instruct --revision d039ab0d4b9311b617e8ffec1d06c8464364aeb3
python -B -m docs.research.experiments.joint_memory_pilot.download_models "$cache/models" SmolVLM-500M-Instruct --revision 753c1752602b5e739af7a7fa6947a635051897a3
$edge = "$cache/models/SmolVLM-256M-Instruct"
$cloud = "$cache/models/SmolVLM-500M-Instruct"
foreach ($part in @('discovery', 'holdout')) {
    python -B -m docs.research.experiments.joint_memory_pilot.run_video "$cache/$part/manifest.json" $edge $cloud "$cache/real_$part.json" --stride 6 --threads 6
}
```

## 长视频回放

### 连续预算与跨时段保留

在同一个连续时钟中渲染 2、10、30 分钟的多工位序列。沿用三路竞争、1.5 秒原始缓存、每秒一次上行机会。固定使用八个新种子，较短设置复用同一序列的前缀。每分钟窗口上限是双向 62,000 字节和 80 条消息，每个窗口各自分配。另测了给定同样总额但允许提前用完的条件。片尾以云端已核验的同一工位、同一事件结局作为保留，前后半段同序编号的事实均保留才算跨时段成对保留。

| 序列 | 本地跟进 | 早查询拉取 | 联合记忆 |
| --- | ---: | ---: | ---: |
| 2 分钟，按分钟供给 | 46 / 80 | 57 / 80 | 67 / 80 |
| 10 分钟，按分钟供给 | 240 / 400 | 264 / 400 | 326 / 400 |
| 30 分钟，按分钟供给 | 710 / 1,200 | 810 / 1,200 | 972 / 1,200 |

30 分钟时，联合方案前、中、后三段分别为 326、324、322 / 400，本地跟进为 240、234、236 / 400。相隔约 15 分钟的两段证据在片尾同时保留 **481/600** 对，本地跟进 **217/600**，早拉取 **266/600**。联合方案使用 14,661,902 字节，本地跟进使用 14,745,009 字节，早拉取使用 1,445,335 字节。晚拉取未恢复已过期结果。片尾评价只检验所需事实是否同时可得，回答需要进一步推理的问题仍需单独评测。

| 30 分钟预算与时延 | C 全程正确 | C 最后十分钟 |
| --- | ---: | ---: |
| 全程仅一份单分钟额度 | 33 / 1,200 | 0 / 400 |
| 30 份单分钟额度开头一次性发放 | 937 / 1,200 | 137 / 400 |
| 每分钟补充，额外反馈时延 0 秒 | 972 / 1,200 | 322 / 400 |
| 每分钟补充，额外反馈时延 5 秒 | 0 / 1,200 | 0 / 400 |

A、B 在按分钟下分别为 47 和 0 / 1,200。当前贪心调度容易把额度消耗在可见度高的竞争片段，覆盖消息也占用双向预算。全程总额相等时，分段限额提升了后段保留。反馈的额外时延超出事件内证据窗口时，持续供给也无法挽回。

补充检查使用四个新种子，为每个工序加入 0–4 秒开工偏移，并用 36.5、59.5、120.5 秒三个与原工序不同步的预算窗口。保持近似相同的单位时间额度，C 的保留数为 425–463 / 600，本地跟进为 189–194 / 600。逐窗口核对实际字节和消息数均在上限内。

### 单一事件跨分钟

额外控制后续结局出现前的等待时长。端侧事件键保持稳定，并在首段和结局间插入无候选画面。增加 10、60 或 300 秒后，默认 10 秒记录有效期下，联合方案均为 0/8；让已发出的需求能覆盖相应等待时长后，均为 8/8、本地跟进为 7/8。这一小试验隔离了有效期，真实视频中的跨镜头身份对齐和过期需求管理仍待测量。

### MemInStream 长前缀标注

按提问前缀分桶，对 3,799 道题只做时间筛查。10 分钟及以上有 66 道，26 道有多段证据且首末跨度至少 5 分钟。最长前缀 26 分 25 秒。30 秒原始缓存加 5 秒请求时延下，45/66 全部标注证据到请求时已过期。120 秒缓存下有 32/66 同时具备较早证据过期、后段可取和可提前发出反馈的时间条件。此计算用标注给出机会规模，实际语义需求的发出与完成由模型回放验证。来源为 [MemInStream 官方标注](https://github.com/HKUST-LongGroup/MemInStream#annotation-structure)。

对更长视频补看了 LVBench 的 103 段视频，时长约 30–140 分钟。将提问时刻设在片尾，丢弃缺失或倒序的 15 条线索区间。在剩余 1,534 道题中，120 秒缓存加 5 秒请求时延会使 1,398 道题的整个标注线索区间过期。该估计检验提前保留的价值。单个线索区间无法单独确认采集期间是否有可解释的前驱事件，LVBench 在此处只用于离线时序核查。来源为 [LVBench 官方标注](https://huggingface.co/datasets/zai-org/LVBench/blob/main/video_info.meta.jsonl)。

### 真实长前缀冻结模型回放

用原始长视频和已有冻结端云模型，每十秒取一帧。120 秒是原始缓存期限，两分钟分段预算是对通信额度的另一个约束。所有变体共有同一个全程字节与消息上限。按段限额的变体仍接受全程上限，且共用同一批输入画面和云端识别器。

| 来源与提问前缀 | 可被抽样覆盖的标注区间 | A | B / 本地跟进 / C | 分段 A | 分段 B / 本地跟进 / C |
| --- | ---: | ---: | ---: | ---: | ---: |
| YouTube 一，10 分 30 秒 | 4 / 4 | 3 | 2 | 3 | 3 |
| YouTube 二，10 分 30 秒 | 4 / 4 | 3 | 2 | 0 | 0 |
| S-EMBER，19 分 55 秒 | 4 / 4 | 1 | 0 | 1 | 1 |
| 合计 | 12 / 12 | 7 | 4 | 4 | 4 |

三段视频均使用原始时序。YouTube 第一段分段后最后一张到达云端的 C 画面由 280 秒延后至 510 秒，标注证据增加一个区间。第二段分段后丢掉了原来保留的两个区间。S-EMBER 分段后可到达的证据从 0 个区间增加至 1 个。固定分段预算可以改善长时证据覆盖，也可能压制某个时段的有效传输。

端侧 246 张抽样图像中仅两张被判为活动开始。云端在所有策略实际收到的 121 个唯一图像中未识别出需求触发信号。C 与 B 共用同一选择结果，未产生双向需求闭环增益。全程限额下 C 使用 683,734 双向字节并保留 4/12 个区间，A 使用 790,887 字节并保留 7/12。两分钟限额下 C 与 A 各保留 4/12，实际分别使用 642,289 和 733,245 字节。各变体均未保齐单题所需的全部四个区间。该小样本评价针对证据保留，问答及实际设备时延仍需验证。

```powershell
$cache = 'docs/research/experiments/joint_memory_pilot/cache'
python -B -m docs.research.experiments.joint_memory_pilot.run_long --seeds 8 |
    Set-Content -Encoding UTF8 "$cache/long_controlled.json"
$base = 'https://hf-mirror.com/datasets/zizi32/MemInStream/resolve/main'
$annotations = 'docs/research/experiments/hbf_pilot/cache/annotations.json'
python -B -m docs.research.experiments.joint_memory_pilot.fetch $annotations "$cache/long_samples" "$base/videos_005.zip" "$base/videos_008.zip" "$base/videos_009.zip" --max-megabytes 210 --case-id EFF42A5DE1F8B923477FF3E76201FA2C239B2AEF733CE5D80B88B3510E082629 --case-id 17225c440f24eb717c07d54944534a41d2d3b7b1a7b695af10a1d5018177ebf8 --case-id d7b8e5e7486a9872df3aaecdce9acb7616ed11ad870262185cd1f9946bad7325
python -B -m docs.research.experiments.joint_memory_pilot.run_video "$cache/long_samples/manifest.json" "$cache/models/SmolVLM-256M-Instruct" "$cache/models/SmolVLM-500M-Instruct" "$cache/long_video.json" --stride 10 --threads 6 --also-window-seconds 120
```

## 适用条件

当前最有依据的候选是短缓存、稀疏发送下的多工位过程核验。竞争候选需在同一批发送机会中出现，端侧应能稳定匹配实体和事件，云端则能从已收到的线索确定某个未核验状态。后续证据还需在反馈送达时或之后可匹配，在事后查询之前失去可取性。填充长历史或需要较强视觉语义的任务才有理由为反馈付出额外成本。普通单状态检测有廉价端侧替代，异质视频上的通用阶段提示又难以生成可靠反馈。受控机制实验适合隔离因果因素，开放视频适合量化真实的证据保全与问答。

正式评测可沿用 Muse 的问答质量、查询时延和采集期同步开销，并沿用 MemoVAD 的云调用比例、端侧性能与模块消融。两者的实验口径分别见 [Muse](https://arxiv.org/html/2612.01295v1#S3) 和 [MemoVAD](https://ijcai.org/proceedings/2026/618)。
