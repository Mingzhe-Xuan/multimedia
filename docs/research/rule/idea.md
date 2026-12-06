# idea 规范

## Topics

- Network and OS support for AI-generated and AI-serving multimedia systems
- System support for multimodal foundation models and AI-native multimedia
- Agent communication and coordination for multimedia generation and streaming
- Semantic communication and task-oriented multimedia delivery
- Real-time multimedia transport and low-latency communication
- Virtual reality (VR), augmented reality (AR) and immersive systems
- Deep learning approaches to improve multimedia delivery and processing
- Cloud architectures for multimedia coding and processing
- Emerging network systems for multimedia applications
- Medical, surveillance and autonomous driving multimedia systems
- Network-distributed media processing
- Networked GPUs/TPUs, graphics and virtual environments
- Audio, image and video analytics systems
- System support for multimedia interaction with humans
- Internet-scale multimedia systems

> 优先选择问题明确、方法导向、低风险、易验证、易展示、具有创新空间的方向。

| 补充原则 | 具体要求 | 优先级 |
|--------|--------|--------|
| 问题真实性 | 现有方法存在可观察、可复现的缺陷，而非人为创造问题 | 极高 |
| 创新独立性 | 避免仅仅拼接现有模块，具有独立的方法创新点 | 极高 |
| 前期可验证性 | 能够在1～2天内通过实验验证核心假设 | 极高 |
| 算力可控性 | 最多使用1～2个 Pro 6000 GPU（单卡 96GB 显存）进行实验 | 极高 |
| 基线可复现性 | 有成熟的开源代码、公开实验结果和明确对比对象 | 高 |
| 方法通用性 | 尽量不绑定单一模型、数据集或应用场景 | 高 |
| 消融实验友好 | 方法各模块能够独立拆解，验证各自贡献 | 高 |
| 机制可解释性 | 不仅能证明方法有效，还能解释为什么有效 | 高 |
| 高展示度 | 能通过直观案例、前后对比、可视化或简短 Demo，清楚展示问题、方法作用和实际收益 | 高 |
| 研究失败可控 | 即使主假设不成立，仍有机会获得有价值的分析结论 | 高 |
| 外部依赖可控 | 尽量避免依赖人工标注、人工评测或不稳定的第三方服务 | 高 |

## 不做全量模型训练，仅做推理阶段后处理

推荐完全 Training-free，也允许少量参数学习。不得使用大规模模型训练，避免算力消耗过大、实验周期过长、结果难以复现。

## 优先使用现有标准数据集

除了数据集现成，还应要求评测协议成熟、数据质量可靠、评价指标明确，并尽量规避数据污染和基准饱和问题。

## 优先方法导向而非场景导向

更准确地说，应该是问题驱动、方法导向、场景验证。先发现共性问题，再提出通用方法，而不是先设计一个方法，再寻找可以使用它的场景。

## 避开过度拥挤赛道

不一定要选择冷门领域，更理想的是选择成熟研究领域中的未充分解决问题。这样既有现成的研究基础，又有创新空间，不需要从零论证研究意义。

## 优先选择高展示度的方向

理想情况下，能够用一张核心图、一段短视频或一个简短 Demo，让非本细分领域的读者快速理解现有方法的问题、所提方法的关键作用和改进效果。展示内容应直接体现核心方法的贡献，并与代表性案例和定量评测结果相互印证。
