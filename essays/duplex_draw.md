# 全双工语音生图：功能参考论文与公开实现索引（2026）

> 更新日期：2026-11-27  
> 范围：以 **语音识别 → 增量文本处理 → 图像生成/编辑** 为目标，仅汇总可借鉴的**论文中已提出或验证的功能机制、论文链接及公开实现情况**。不含项目部署步骤、代码改造、创新点或论文选题建议。  
> **重要区分**：下列多数研究仅覆盖一个功能环节；“论文方法可参考”不等于已实现完整的全双工语音生图。  
> 代码状态：**公开**＝确认有相关代码仓库；**部分公开**＝仓库存在但不能保证全部权重/功能完整；**未确认**＝未找到可核实的官方实现。代码公开也不保证开箱即用。

## 1. 流式语音识别与实时交互状态

| 论文（年份） | 可参考的已研究功能 | 论文 | 官方实现 / 状态 | 适用边界 |
|---|---|---|---|---|
| **X2Streaming-ASR: Wait When Uncertain, Emit When Ready for Streaming ASR**（2026） | 将流式识别拆成 **When to Commit / What to Commit**；稳定前缀确认，减少转写抖动 | [arXiv:2609.08672](https://arxiv.org/abs/2609.08672) | [X2Streaming-ASR](https://github.com/X-Square-Robot/X2Streaming-ASR) · **公开** | 输出文本与提交时机，不判断图像生成动作 |
| **X2-Turn: Frame-Synchronous Dual-Head Modeling for Joint Streaming ASR and Turn State Prediction**（2026） | 共用流式音频特征，联合预测文本和 `speaking`、`turn_end`、`uncertain` 等状态 | [arXiv:2608.10878](https://arxiv.org/abs/2608.10878) | [X2-Turn](https://github.com/X-Square-Robot/X2-Turn) · **部分公开**（核对各阶段权重） | 面向语音轮次状态，不直接输出图像 |
| **SoulX-Duplug: Plug-and-Play Streaming State Prediction Module for Realtime Full-Duplex Speech Conversation**（2026） | 结合流式文本与语音特征的语义 VAD／轮次状态判断，区分停顿与语义结束 | [arXiv:2603.14877](https://arxiv.org/abs/2603.14877) | [SoulX-Duplug](https://github.com/Soul-AILab/SoulX-Duplug) · **公开**（含服务和训练资料） | 预测对话状态，不能直接等同于视觉语义完成判断 |

## 2. 语义触发、推测执行与全双工调度

| 论文（年份） | 可参考的已研究功能 | 论文 | 官方实现 / 状态 | 适用边界 |
|---|---|---|---|---|
| **LTS-VoiceAgent: A Listen-Think-Speak Framework for Efficient Streaming Voice Interaction via Semantic Triggering and Incremental Reasoning**（EMNLP 2026） | Dynamic Semantic Trigger：在有意义的语音前缀上启动推理；后台状态维护与前台推测求解 | [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1712/) | **未确认**可复现官方仓库 | 原任务是语音问答/回复，不是图像生成 |
| **Voice-Light: A Full-Duplex Cascaded Voice Agent with Causal Turn-Taking and Speculative Generation**（2026） | 因果轮次检测、重叠语音处理、私有推测输出、撤销已失效的候选回复 | [arXiv:2609.20995](https://arxiv.org/abs/2609.20995) | [Voice-Light](https://github.com/BertilBraun/Voice-Light) · **公开** | 处理语音回复播放与历史；图像结果提交需不同机制 |
| **Stream RAG: Instant and Accurate Spoken Dialogue Systems with Streaming Tool Usage**（ICML 2026） | 用户输入尚未结束就预测工具请求并提前执行，隐藏耗时操作的等待时间 | [PMLR](https://proceedings.mlr.press/v306/arora26a.html) | **未确认**官方完整仓库 | 论文研究的是检索工具，不是图像采样 |
| **When Does Streaming Tool Use Help? Characterizing Tool-Intent Stabilization in Streaming Retrieval-Augmented Generation**（2026） | 定义、测量流式输入中工具意图稳定的时间点，区分过早预测和真正可执行的前缀 | [arXiv:2606.20113](https://arxiv.org/abs/2606.20113) | **未确认**官方完整仓库 | 研究工具请求稳定性，属于调度侧参考 |

## 3. 实时文生图与低步数生成／编辑

| 论文（年份） | 可参考的已研究功能 | 论文 | 官方实现 / 状态 | 适用边界 |
|---|---|---|---|---|
| **DreamLite: A Lightweight On-Device Unified Model for Image Generation and Editing**（ECCV 2026） | 单个轻量模型同时执行 T2I 与文字指导编辑；渐进式步数蒸馏；低计算量推理 | [arXiv:2603.28713](https://arxiv.org/abs/2603.28713) | [DreamLite](https://github.com/ByteVisionLab/DreamLite) · **公开**（推理代码） | 图像质量、复杂提示遵循仍需与大模型分开评估 |
| **StreamDiffusion: A Pipeline-level Solution for Real-Time Interactive Generation**（ICCV 2025，重要基础工作） | Stream Batch、残差式 CFG 等流水线加速；连续输入驱动高吞吐 T2I/I2I | [ICCV 论文](https://openaccess.thecvf.com/content/ICCV2025/papers/Kodaira_StreamDiffusion_A_Pipeline-level_Solution_for_Real-Time_Interactive_Generation_ICCV_2025_paper.pdf) | [StreamDiffusion](https://github.com/cumulo-autumn/StreamDiffusion) · **公开** | 是流式图像推理，不自带语音理解和修改状态管理 |
| **SemanticDraw: Towards Real-Time Interactive Content Creation from Image Diffusion Models**（CVPR 2025，重要基础工作） | 实时区域化文字条件、多个 Prompt 协同、语义画笔与交互画布 | [CVPR 论文](https://openaccess.thecvf.com/content/CVPR2025/papers/Lee_SemanticDraw_Towards_Real-Time_Interactive_Content_Creation_from_Image_Diffusion_Models_CVPR_2025_paper.pdf) | [SemanticDraw](https://github.com/ironjr/semantic-draw) · **公开** | 区域交互由用户控制，不是口语场景编辑解析器 |

## 4. 多轮场景状态、上下文理解与复杂编辑

| 论文（年份） | 可参考的已研究功能 | 论文 | 官方实现 / 状态 | 适用边界 |
|---|---|---|---|---|
| **Talk2Image: A Multi-Agent System for Multi-Turn Image Generation and Editing**（AAAI 2026） | 多轮指令意图分析、任务分解、模型调用编排和视觉反馈 | [AAAI 正式论文](https://ojs.aaai.org/index.php/AAAI/article/view/40519) | **未确认**官方完整仓库 | 对话式图像编辑，不包含连续语音时间线 |
| **VINCIE: Unlocking In-context Image Editing from Video**（ICLR 2026） | 从历史文本及图像构成的上下文序列中进行下一轮编辑；多轮编辑评测 | [ICLR 论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/baf0fab890edc9dce805d7c518058712-Abstract-Conference.html) | [VINCIE](https://github.com/ByteDance-Seed/VINCIE) · **公开** | 要求图文上下文，不处理语音识别 |
| **AnchorEdit: Maintaining Temporal Consistency in Multi-turn Image Editing via Causal Memory**（2026） | 使用因果记忆和多轮历史维护长编辑链中的对象身份、风格及场景一致性 | [arXiv:2606.11751](https://arxiv.org/abs/2606.11751) | [AnchorEdit](https://github.com/xuhang07/AnchorEdit) · **公开** | 大模型多轮编辑机制，不代表零成本实时更新 |
| **MIRA: Multimodal Iterative Reasoning Agent for Image Editing**（CVPR Findings 2026） | 视觉反馈→预测原子编辑指令→执行→再次观察的闭环，直至停止 | [CVPR 论文](https://openaccess.thecvf.com/content/CVPR2026F/html/Zeng_MIRA_Multimodal_Iterative_Reasoning_Agent_for_Image_Editing_CVPRF_2026_paper.html) | **未确认**可用官方代码：项目页代码链接仍是占位 | 迭代视觉编辑，不是流式语音控制 |
| **MTEdit: Packed Trajectories Beat Rollouts for Multi-Turn Image Editing**（2026） | 利用打包编辑轨迹构建多轮训练数据，减少长编辑链的目标图像漂移 | [arXiv:2610.23751](https://arxiv.org/abs/2610.23751) | [MT-Forcing 项目](https://github.com/houyuanchen111/mt-forcing) · **部分公开／需核查对应模块** | 重点在多轮编辑训练数据与模型，不是实时交互 |

## 5. 局部编辑、跨轮一致性与计算复用

| 论文（年份） | 可参考的已研究功能 | 论文 | 官方实现 / 状态 | 适用边界 |
|---|---|---|---|---|
| **RegionCache: Semantic-Aware Region Reuse for Efficient Multi-Turn Image Generation**（IJCAI 2026） | 利用相邻 Prompt 的变化识别需重绘区域，缓存并重用未变化区域的扩散计算 | [IJCAI 论文](https://ijcai.org/proceedings/2026/150) | [RegionCache](https://github.com/hebutBryant/RegionCache) · **公开** | 论文主要在 PixArt-α 上验证，不能直接认为适用任意图像模型 |
| **CacheEdit: Efficient Multi-round Image Editing via Adaptive Token-wise Reuse**（ICML 2026） | 自适应 token 级别复用，减少连续多轮图像编辑中的重复计算 | [PMLR](https://proceedings.mlr.press/v306/yu26e.html) | **未确认**官方公开代码 | 缓存兼容性与运行条件依赖具体模型 |
| **FreqEdit: Preserving High-Frequency Features for Robust Multi-Turn Image Editing**（CVPR 2026） | 通过频域与去噪轨迹补偿，减少多次编辑的细节和纹理退化 | [CVPR 论文](https://openaccess.thecvf.com/content/CVPR2026/html/Liao_FreqEdit_Preserving_High-Frequency_Features_for_Robust_Multi-Turn_Image_Editing_CVPR_2026_paper.html) | [FreqEdit](https://github.com/FreqEdit/FreqEdit) · **公开** | 侧重连续编辑质量，不等于 GPU 采样可即时抢占 |
| **LiveEdit: Towards Real-Time Diffusion-Based Streaming Video Editing**（ECCV 2026，跨任务参考） | 实时视频编辑中的背景稳定、非编辑区域保留和流式缓存 | [arXiv:2606.26740](https://arxiv.org/abs/2606.26740) | [LiveEdit](https://github.com/cp-cp/LiveEdit) · **公开** | **视频编辑**论文；不直接解决静态语音生图 |

## 6. 数据集与能力评测论文

| 论文 / 基准（年份） | 已覆盖的功能或评测内容 | 论文 / 主页 | 公开资源 / 状态 | 适用边界 |
|---|---|---|---|---|
| **Inter-Edit: First Benchmark for Interactive Instruction-Based Image Editing**（CVPR 2026） | 简短语言指令 + 粗略空间提示；定位精度、编辑准确性、未编辑区域保持 | [CVPR 论文](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_Inter-Edit_First_Benchmark_for_Interactive_Instruction-Based_Image_Editing_CVPR_2026_paper.html) | [Inter-Edit](https://github.com/Delong-liu-bupt/Inter-Edit) · **公开** | 不含原生语音流 |
| **VINCIE / MSE-Bench**（ICLR 2026） | 一段历史对话中的多轮图像编辑连贯性、上下文依赖 | [ICLR 论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/baf0fab890edc9dce805d7c518058712-Abstract-Conference.html) | [MSE-Bench 与 VINCIE](https://github.com/ByteDance-Seed/VINCIE) · **公开** | 以多轮图文输入为主 |
| **YANAMI: A Large-Scale Multimodal Dataset and Benchmark for Multiturn Stateful Interaction**（2026） | 历史对话状态继承、约束修改、跨轮指代、视觉状态恢复与生成 | [项目页 / 论文](https://rowletqwq.github.io/YANAMI/) | [项目页中 Dataset / Benchmark](https://rowletqwq.github.io/YANAMI/) · **公开资源入口** | 不包含连续语音及 ASR 时间戳 |
| **CompBench: Benchmarking Complex Instruction-guided Image Editing**（CVPR 2026） | 复合编辑指令、细粒度属性与复杂编辑遵循情况 | [项目主页](https://comp-bench.github.io/) | [CompBench](https://github.com/comp-bench/CompBench) · **公开** | 图像编辑复杂度基准，不是全双工评测 |
| **LTS-VoiceAgent / Pause-and-Repair Benchmark**（EMNLP 2026） | 自然停顿、口语自我纠正、语义前缀稳定性和推测决策 | [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1712/) | **未确认**独立公开 benchmark 仓库 | 评测对象主要是流式语音推理 |

---

## 7. 按功能查找论文（快速索引）

| 需要参考的功能 | 直接查阅 |
|---|---|
| 流式 ASR 可靠前缀确认 | X2Streaming-ASR |
| 语音是否说完、是否值得继续听 | SoulX-Duplug、X2-Turn |
| 未说完时语义触发下游任务 | LTS-VoiceAgent、Stream RAG、Tool-Intent Stabilization |
| 语音中断、推测生成与撤销 | Voice-Light |
| 快速文生图与低步数图像编辑 | DreamLite、StreamDiffusion、SemanticDraw |
| 多轮图像语义与历史状态 | Talk2Image、VINCIE、AnchorEdit |
| 复杂编辑的视觉反馈与任务分解 | MIRA |
| 连续局部修改和无关区域保留 | RegionCache、FreqEdit、Inter-Edit |
| 跨轮缓存和计算复用 | RegionCache、CacheEdit |
| 多轮一致性、指代与约束恢复的评测 | MSE-Bench、YANAMI、CompBench |

**资料核对说明**：论文链接以 arXiv、ACL、AAAI、PMLR、CVF、IJCAI、ICLR 和作者项目页为主；公开代码优先使用论文作者或官方团队仓库。部分项目仅有代码入口而未核实所有权重、模型检查点或依赖能否完整运行。所有列出的系统均不应被误读为已完整实现“ASR → 静态图像持续生成和编辑”的全双工闭环。
