# 实验环境

## Muse 复现

- 2026-12-07 11:55 +08:00。本地组件环境为 Python 3.12.7、PyTorch 2.11.0+cpu、Transformers 4.57.3、NumPy 1.26.4 和 scikit-learn 1.6.1。Guqq3 环境选择独立任务目录，先核对系统 Python、CUDA 和空间，再用 `python -m venv` 创建。安装和实际版本将在创建后追加。
- 2026-12-07 12:00 +08:00。Guqq3 系统 Python 3.10.12，RTX PRO 6000 Blackwell 96 GB，驱动 580.196.07。计划使用 `python3 -m venv .venv-qwen`，CUDA 12.8 PyTorch `2.7.1`、Transformers `4.57.3`、NumPy `1.26.4`、scikit-learn `1.6.1`、PyAV `14.4.0`、pyarrow `19.0.1`、huggingface-hub `0.36.0`。先引导 PySocks，再安装依赖。通过 `pip check` 和 Slurm 冒烟验证。
- 2026-12-07 12:01 +08:00。系统 `ensurepip` 缺失，切换到同目录的 `python3 -m venv --without-pip`，通过固定 PyPI wheel 引导 pip `25.2` 与 PySocks `1.7.1`。任务路径暂用根盘 `/home/xmz/muse_reproduction`，环境和临时下载均在该路径内。
- 2026-12-07 12:03 +08:00。pip `25.2` 与 Python 3 的 PySocks `1.7.1` wheel 验证 SHA-256 后安装成功。PyTorch 安装因 Vlab 转发中断停在 `nvidia-cuda-nvrtc-cu12`，完整环境和 GPU 尚未验收。
- 2026-12-07 12:19 +08:00。改用可在本地准备、通过 SFTP 续传的 CPython 3.10 Linux x86_64 wheelhouse。按 `torch 2.7.1+cu128` 官方 wheel 元数据显式加入 Linux CUDA 与 Triton 依赖，并加入匹配的 torchvision 0.22.1+cu128。固定 VideoLLaMA3 处理器还导入 OpenCV、ffmpeg-python、imageio、decord，已纳入共享离线依赖清单。
- 2026-12-07 12:20 +08:00。跨平台解析确认计划中的 PyAV `14.4.0` 没有匹配 CPython 3.10 Linux wheel。固定为本地流水线已验证的 `13.1.0`，保持预构建 wheel 安装，避免服务器编译。
- 2026-12-07 13:14 +08:00。Hugging Face 授权环境计划保留现有任务 venv `/home/xmz/muse_reproduction/.venv-qwen`，安装 Hugging Face Hub `0.36.0` CLI。认证位置单独放在权限 700 的 `/home/xmz/muse_reproduction/hf-auth`，模型和数据仍在已通过作业 40 读写检查的 `/data/xmz/muse_reproduction`。Token 由用户在自己的 SSH 终端隐藏输入，不存入 Git 凭据。
- 2026-12-07 13:16 +08:00。CLI 安装连接未通过 Git 同步门禁，未修改任务 venv。可由用户在 Guqq3 自己的终端隐藏输入 HF 只读 token 到 `/home/xmz/muse_reproduction/hf-auth/token`，不依赖在线安装。实际下载时设置 `HF_HOME=/home/xmz/muse_reproduction/hf-auth`，公开文件范围校验不变。
- 2026-12-07 13:59 +08:00。复现任务 venv 已从校验后的引导包离线安装 requests `2.34.2` 和固定传输依赖。56 个 CPython 3.10 Linux wheels 已在本地逐文件校验 SHA-256，并匹配到 PyPI 与 PyTorch 官方 URL。优先经 Slurm 按相同字节和摘要下载到数据盘 wheelhouse，再离线安装整套依赖。
- 2026-12-07 14:34 +08:00。VideoLLaMA3 固定官方快照在 Transformers `4.57.3` 导入阶段失败。按作者环境为第二套 backbone 固定 `transformers==4.46.3` 和 `tokenizers==0.20.3`，另用独立 venv 安装相同 CUDA PyTorch 2.7.1+cu128 和额外两枚已核验 Linux wheel。首先在 Windows 项目隔离缓存通过实际预处理和小模型测试，Guqq3 第二套 venv 待链路恢复后创建。
- 2026-12-07 14:50 +08:00。Guqq3 现有 .venv-qwen 从 SFTP 完整引导 tar 离线装入七项依赖。服务端已按外部包及内部 wheels 分别验证 SHA-256。实际导入 requests 2.34.2 和 huggingface_hub 0.36.0 成功，完整 CUDA 依赖待获取。

- 2026-12-07 15:11 +08:00。核对固定 Hugging Face Hub 0.36.0 的标准 HF_HOME 凭证位置。Guqq3 链路不稳定时，用户可在 SSH 的 Bash 中离线隐藏输入，使用权限 700 的项目认证目录与默认权限 600 的 token 文件，保留已有凭证。验证时将 HF_HOME 指向项目认证目录。

- 2026-12-07 15:24 +08:00。任务 Hugging Face 凭证已安装至 /home/xmz/muse_reproduction/hf-auth/token，目录 700、文件 600。Guqq3 的 Hub 0.36.0 从对应 HF_HOME 验证加载成功。官方制品网络路径单独验收。

- 2026-12-07 17:44 +08:00。计划把固定 wheelhouse 的 safetensors 0.8.0 和 tokenizers 0.22.2 按官方 SHA-256 发布后，无索引安装到既有 .venv-qwen 任务环境。然后验证包版本及已落盘官方 Qwen tokenizer 编解码。CUDA 和整套包依赖继续单独验收。

- 2026-12-07 17:48 +08:00。Guqq3 .venv-qwen 已离线安装并可导入 safetensors 0.8.0、tokenizers 0.22.2。两个 wheel 均按既有固定官方 SHA-256 校验。正式 tokenizer 的往返文字一致，词表含扩展 token 共 151,655。

- 2026-12-07 18:12 +08:00。计划在既有 .venv-qwen 离线发布并安装 PyAV 13.1.0，文件须匹配本机固定官方 SHA-256，无索引、无额外依赖安装。实测打开已核验的 Video-MME Short MP4 并解码首帧。

- 2026-12-07 18:14 +08:00。Guqq3 已按官方 SHA 离线安装 PyAV 13.1.0。统一的视频首帧诊断用该任务 venv 读取真实 Video-MME Short 文件，得到 1280×720 帧。VideoLLaMA3 公共元数据已在固定模型目录发布并二次哈希。

- 2026-12-07 18:47 +08:00。CUDA 安装计划为两个隔离 Python 3.10 venv，共用已核官方 cu128 wheels；Qwen 固定 Transformers 4.57.3，VideoLLaMA3 固定 Transformers 4.46.3 和 tokenizers 0.20.3。Slurm 中源只使用已校验本地 wheelhouse，数据盘存临时展开，无索引安装后执行 pip check 和双环境分配到 CUDA 的 BF16 测试。

- 2026-12-07 19:15 +08:00。Linux 依赖修复固定 hf-xet 1.2.0，文件 "hf_xet-1.2.0-cp37-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl" 的官方 SHA-256 为 3651fd5bfe0281951b988c0facbe726aa5e347b103a675f49a3fa8144c7968fd，放在独立补充目录，保留已验证主清单。

- 2026-12-07 19:35 +08:00。作业 64 的两个隔离环境已实际安装成功。Qwen 使用 Transformers 4.57.3 和 tokenizers 0.22.2；VideoLLaMA3 使用 Transformers 4.46.3 和 tokenizers 0.20.3；共享 PyTorch 2.7.1+cu128、PyAV 13.1.0、decord 0.6.0 和 Linux hf-xet 1.2.0。原始 decord 文件验 SHA，Python 3.10 实际解码验证通过；派生包只对齐 WHEEL 中的 py3-none-manylinux2010 标签并重算 RECORD，libdecord.so SHA 不变。两套 pip check 均无问题。

- 2026-12-07 20:13 +08:00。为等待 Guqq3 正式模型传输期间的 VideoLLaMA3 正式权重 CPU 接口验收，计划在本地忽略缓存创建隔离 Python 3.12 venv。沿用当前 Windows Torch 2.11.0、TorchVision 0.26.0 和 PyAV 13.1.0，环境内单独固定 Transformers 4.46.3、tokenizers 0.20.3 和官方 Windows decord 0.6.0。沿用任务快照并离线推理。

- 2026-12-07 20:56 +08:00。Windows CPU 验收 venv 已用 Python 3.12.7 隔离创建在缓存目录，继承本机 Torch。沿用已核验的通用 wheel 离线安装 Transformers 4.46.3 和 accelerate 1.10.1。Windows 平台同版本的 decord 0.6.0 和 opencv-python-headless 4.11.0.86 从 PyPI 官方仓库按区间落盘，完整 SHA 校验通过，两者均已离线安装和实际导入。Windows tokenizers 0.20.3 仍需校验后安装。

- 2026-12-07 20:59 +08:00。PyPI 公布的 Windows tokenizers 0.20.3 文件从既有暂存恢复至 2,380,725 字节，完整 SHA-256 为 44def74cee574d609a36e17c8914311d1b5dbcfe37c55fd29369d42591b91cf2，已在独立 venv 离线安装并启动正式快照验收。

- 2026-12-08T17:34+08:00。最终结果包本机复算依赖检查通过。Python 3.12.7，解释器 F:\Anaconda\python.exe，pyarrow 22.0.0，pandas 3.0.0。三份真实原标注已被 adapter 成功读取，未安装或更改现有包。pandas 对现有可选 numexpr/bottleneck 版本发出提示，本次原标注读取与覆盖检查成功。

- 2026-12-08T19:53+08:00。本地协议 2 完整回归在既有 Python 环境中使用进程级 USE_TF=0、USE_FLAX=0，仅启用本项目使用的 PyTorch 后端进行 Transformers 测试；未安装、升级或改动包。35 项测试通过。此前默认发现无关 TensorFlow 后端增加启动耗时，不影响测试断言与生产 Torch 路径。
