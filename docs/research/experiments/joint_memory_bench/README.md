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

## 运行

依赖 PyAV、NumPy、ONNX Runtime、RapidOCR 1.4.4 及其依赖。在工作区根目录运行。

```powershell
$cache = 'docs/research/experiments/joint_memory_bench/cache'
python -B -m docs.research.experiments.joint_memory_bench.fetch "$cache/sample" --per-split 6
python -B -m docs.research.experiments.joint_memory_bench.run "$cache/sample/manifest.json" "$cache/discovery_dense.json" --split discovery --detector-size 640 --stride 0.25 --uplink-seconds 0.25
python -B -m docs.research.experiments.joint_memory_bench.run "$cache/sample/manifest.json" "$cache/holdout_dense.json" --split holdout --detector-size 640 --stride 0.25 --uplink-seconds 0.25
python -B -m docs.research.experiments.joint_memory_bench.screen_herbench "$cache/herbench_lite_v2.parquet"
```
