# HBF 首轮小试验

本目录用 MemInStream 的公开标注统计固定缓存窗口的证据淘汰情况，并用真实视频做前缀检查和 FIFO 回放。输入包括官方 JSON 和按需下载的视频。输出包括分组统计、带时间戳的抽帧表以及提问时仍在缓存内的标注证据帧。下载数据和生成画面存放在 `cache/`。

## 实际结果

目标是区分两个事件。第一，提问时原始证据已从定时缓存淘汰。第二，在淘汰前确实出现了能够指向这段证据的线索。第一项可以用全量标注核算。第二项需要检查视频，本轮结果只用于早期诊断。

### 提问时全部标注证据已过期

严格按 `query_time - max(evidence_end) > window` 计数。刚好处于边界的帧视为仍在缓存内。统计假设缓存只有固定时间窗口，保留策略、语义记忆和其他可替代证据属于后续实验。

| 分组 | 道数 | 15 秒 | 30 秒 | 60 秒 |
| --- | ---: | ---: | ---: | ---: |
| 全部 | 3,799 | 2,931（77.2%） | 2,105（55.4%） | 1,254（33.0%） |
| 单段证据 | 1,646 | 1,258（76.4%） | 915（55.6%） | 594（36.1%） |
| 单段证据，六类试点任务 | 991 | 721（72.8%） | 525（53.0%） | 364（36.7%） |
| 来自 S-EMBER | 1,746 | 1,282（73.4%） | 836（47.9%） | 446（25.5%） |
| 来自 S-EMBER，单段证据且属于六类试点任务 | 634 | 518（81.7%） | 346（54.6%） | 202（31.9%） |

全量覆盖 3,379 个不同视频，末段证据结束到提问的中位间隔为 36 秒。六类试点任务为动作或事件回忆、属性回忆、实体或物体回忆、最近状态回忆、空间或位置回忆和状态转移追踪。

### 第一组视频检查

从第 006 个归档每档选两个体积较小的候选，分档依据是最后证据结束到提问的间隔 `(15, 30]`、`(30, 60]` 和 `>60` 秒。其中五条是教程，一条来自 OpenEQA。以约 2 秒间隔检查视频，从证据开始前 6 秒看到提问时或证据结束后 60 秒，以较早者为准。两个近似线索另以约 1 秒间隔放大查看。检查使用画面，样本在选取和前缀定位时使用了离线标注，未采用独立盲审。

| 样本 | 标注证据 / 提问（秒） | 前缀观察 |
| --- | --- | --- |
| 1 | 13–20 / 48 | 扫描结果随画面切换消失。后续安装指导没有提示需回查此前的扫描结果。 |
| 2 | 195–222 / 250 | 223 秒左右切换到曲线工具，可能触发按阶段回存。此前的绿、红变化在到达时就很显眼，且阶段切换没有指明要保留色彩顺序。 |
| 3 | 18–23 / 62.62 | 约 25 秒图表更新。它提示标签编辑已经完成，但没有提示此前对话框的位置值得保留。短时事件回存也可能覆盖该操作。 |
| 4 | 20–39 / 76 | 从客厅转向走廊，后续画面没有明确指向此前时钟的位置。 |
| 5 | 127–133 / 385 | 早期箭头颜色消失，后续流程图没有指向这个细节。 |
| 6 | 127–135 / 420 | 示例随后切换到曲线和布料章节，未提示此前精确尺寸需要回查。 |

按约 1 帧/秒做 FIFO 回放，提问时仍有任一标注证据帧的样本分别是 **0/6、2/6、4/6**。这是帧与标注的重合计数，答题还取决于幸存帧是否包含所需细节。前缀检查没有确认强延迟线索。样本量小、偏向体积较小的教程，不能估计真实线索比例。

### 第一视角复核

从第 010 个归档补抽两条 S-EMBER 来源的视频，沿用同样的检查流程。提问时仍有标注证据帧的数目分别为 **0/2、0/2、1/2**。

| 样本 | 标注证据 / 提问（秒） | 前缀观察 |
| --- | --- | --- |
| 厨房取物 | 84–87 / 141 | 86 秒可看到拿下花生酱。130 秒画面已转入客厅，只有厨房访问结束信号，未指向最先取出的物件。30 秒窗口在离开厨房前已淘汰这段证据，60 秒窗口在提问时仍覆盖它。 |
| 博物馆参观 | 224–235 / 300 | 228–234 秒可辨识前一展品标题 *The Bill of Rights*。242 秒可读到新展区标题 *A New Nation*，这个场景转移提供了记录前一展品的时机，提问发生在 300 秒。 |

对博物馆案例做了一次固定回存回放。把 242 秒设为人工指定的触发点，30 秒原始缓存覆盖 `[212, 242]`。固定回存触发前 10 秒的一帧（232 秒），它包含前一展品标题。提问时 FIFO 的 `[270, 300]` 已无标注证据，独立保存的帧仍可用。这个案例验证了早于提问的机会，也给出了一个简单同任务基线。触发点由离线核查提供，当前没有自动触发准确率、同预算 HBF 对照或问答增益数据。

## 复现

在工作区根目录执行。`audit.py` 只用 Python 标准库。视频步骤另外使用 `requests`、`av` 和 `Pillow`。此次本地使用 Python 3.12.7、requests 2.32.4、PyAV 13.1.0 和 Pillow 11.1.0。

```powershell
$pilot = 'docs/research/experiments/hbf_pilot'
New-Item -ItemType Directory -Force -Path "$pilot/cache" | Out-Null
curl.exe -fLsS -H 'Accept: application/vnd.github.raw+json' -o "$pilot/cache/annotations.json" 'https://api.github.com/repos/HKUST-LongGroup/MemInStream/contents/MemInStream/annotations.json'
Get-FileHash -Algorithm SHA256 -LiteralPath "$pilot/cache/annotations.json"
python "$pilot/audit.py" "$pilot/cache/annotations.json"

python "$pilot/fetch_sample.py" "$pilot/cache/annotations.json" 'https://hf-mirror.com/datasets/zizi32/MemInStream/resolve/main/videos_006.zip' "$pilot/cache/sample" --max-mib 18 --per-band 2
python "$pilot/prefix_frames.py" "$pilot/cache/sample" --step 2 --window 60
python "$pilot/prefix_frames.py" "$pilot/cache/sample" --fifo

python "$pilot/fetch_sample.py" "$pilot/cache/annotations.json" 'https://hf-mirror.com/datasets/zizi32/MemInStream/resolve/main/videos_010.zip' "$pilot/cache/egocentric" --max-mib 40 --per-band 1 --source S-EMBER
python "$pilot/prefix_frames.py" "$pilot/cache/egocentric" --step 2 --window 60
python "$pilot/prefix_frames.py" "$pilot/cache/egocentric" --fifo
```

本次标注 SHA-256 为 `003fd5ab1d080c45a223916633555f87ffe0a1ef2a4f49e08b422a89eac83b20`。视频下载器检查 HTTP Range 与 ZIP 成员 CRC，仅读取所需归档区域。视频归档来源为 [MemInStream 官方数据说明](https://github.com/HKUST-LongGroup/MemInStream#download-the-videos)。
