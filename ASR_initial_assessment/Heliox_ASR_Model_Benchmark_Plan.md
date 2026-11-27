# 氦氧语音 ASR 模型选型与性能对比实验方案

**文件名**：`Heliox_ASR_Model_Benchmark_Plan.md`  
**技术调研截止**：2026-11-27  
**文档状态**：方案 v1.0；**未进行模型下载、训练或氦氧 ASR 正式评测**  
**任务范围**：中文普通话为主、离线本地 GPU 评测；长录音需单独评估 VAD—切句—转写流水线。  
**证据标记**：`[O]` 官方原始资料确认；`[P]` 项目已有文档中的盘点或历史记录（未重新核验磁盘）；`[A]` 本报告的技术分析与建议；`[T]` 后续必须实际测试/核对。文末参考来源 `[Rxx]` 可直接访问。

> **结论先行**：建议先完成小规模人工核验的氦氧语音—文本对齐，再在冻结的 **ASR 模型选型集（selection benchmark）** 上比较 8 个主模型：**Whisper-large-v3、SenseVoiceSmall、Paraformer-zh、Fun-ASR-Nano-2512、Qwen3-ASR-0.6B、Qwen3-ASR-1.7B、FireRedASR2-AED、GLM-ASR-Nano-2512**。将 **FireRedASR2-LLM、Whisper-turbo、Fun-ASR-MLT-Nano** 等作为扩展组。第二阶段从不同架构中保留 2–3 个，不直接把选型集当作论文最终测试集。这里的推荐是**待验证的实验优先级**，不是已有氦氧实测排名。

---

## 0. 研究问题、判定标准与防误读

### 0.1 需要回答的科研问题

- **RQ1（零样本）**：先进通用 ASR 的原始权重对不同氦氧/高压工况的中文识别能力如何？
- **RQ2（稳健性）**：错误增加更可能集中在特定深度—气体工况、说话人、时长、语音类型、设备或噪声场景吗？
- **RQ3（效率）**：在同一 GPU、同一短句集合上，CER、端到端 RTF、峰值显存和服务负载之间的实际折中是什么？
- **RQ4（可改进性）**：何种架构最适合开发声学补偿、深度条件自适应及 LoRA/Adapter？跨说话人和未知深度是否真正受益？
- **RQ5（完整系统）**：人工切句条件下的 ASR 排名与实际“自动 VAD → 切句 → ASR”长录音系统排名是否一致？

**最重要的两条限制**：其一，不能将**官方发表的普通语音 CER**当作氦氧语音 CER；其二，不能将同一减压过程中的“深度”“气体比例”“采集日期”“压力”相关变化简单解释成某一个独立变量的因果效应。

### 0.2 来源可靠性与报告边界

1. 公开模型信息优先引用论文、官方模型卡、官方仓库；**官网声称的 SOTA/速度不等于本项目实测**。
2. 官方报告中的不同数据集版本、删标点规则、解码设置未必一致。不同团队的公开分数用于**候选筛选，不用于严格横向排名**。
3. “支持长音频”可能是靠内置 VAD/分块拼接，而不是模型无限长的原生上下文；“支持实时”也不必然等于真正低延迟流式解码。
4. 所有模型的实测显存、RTF、CPU 内存、功耗、项目 CER 均标为 **待测**。不根据参数量推断一个精确的运行显存。
5. 本报告只读取已获准访问的项目历史说明和公开网络资料；**没有权限直连本地 `/media/...` 硬盘目录，也没有遍历实际原始 WAV/DOC/DOCX 或运行任何测试**。

---

## 1. 截至 2026-11-27 的模型调研与初选

### 1.1 15 个候选：定位、版本、架构与证据

参数规模为官方公开的**近似**值；`未核定` 表示没有足够可信的公开依据，不补造数值。模型卡上的“7B/8B+”可能只指某一子模块或产品命名，最终仍以加载后的 `sum(p.numel())` 和权重清单核验。

| ID | 模型与精确发布权重 | 机构；初次发布 | 公开规模 | 架构 / 作用 | 主选型优先级 | 官方权重/代码 |
|---|---|---|---|---|---|---|
| M01 | **Whisper-large-v3** | OpenAI；2023-11 | 1.55B | 编码器—自回归解码器，多语言强基线 | **主测**；保持既有研究可比 | [权重](https://huggingface.co/openai/whisper-large-v3) · [代码](https://github.com/openai/whisper) [R01] |
| M02 | **Whisper-large-v3-turbo** | OpenAI；2024-09 | 809M | large-v3 的精简解码器版本 | 扩展；速度对照 | [权重](https://huggingface.co/openai/whisper-large-v3-turbo) · [代码](https://github.com/openai/whisper) [R01–02] |
| M03 | **SenseVoiceSmall** | FunAudioLLM；2024-07 | 234M | 非自回归多任务语音理解；ASR/LID/情感/事件 | **主测**；小模型/后续适配 | [权重](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) · [代码](https://github.com/QwenAudio/SenseVoice) [R03] |
| M04 | **Paraformer-zh（离线）** | 阿里/FunASR；2022 起 | 220M | CIF 相关非自回归 Paraformer；中文专项 | **主测**；低资源/机制对照 | [权重](https://huggingface.co/funasr/paraformer-zh) · [代码](https://github.com/modelscope/FunASR) [R04] |
| M05 | **Paraformer-zh-streaming** | 阿里/FunASR；早期系列，现有独立权重 | 需核定该权重 | 流式 Paraformer；在线对照 | 扩展；仅流式实验 | [权重](https://huggingface.co/funasr/paraformer-zh-streaming) · [代码](https://github.com/modelscope/FunASR) [R04–05] |
| M06 | **Fun-ASR-Nano-2512** | 阿里通义/FunAudioLLM；2025-12 | 800M | 新一代端到端多语/方言 ASR；FunASR 推理 | **主测**；中文与方言覆盖 | [权重](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512) · [代码](https://github.com/modelscope/FunASR) [R06] |
| M07 | **Fun-ASR-MLT-Nano-2512** | 同上；2025-12 | 800M | 31 语言的多语言 Nano 权重 | 扩展；比较专项版与多语版 | [权重](https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512) [R07] |
| M08 | **Qwen3-ASR-0.6B** | 阿里 Qwen；2026-01-29 | 0.6B | 音频编码器 + LLM 解码器；支持离线和流式 | **主测**；新模型/效率折中 | [权重](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) · [代码](https://github.com/QwenLM/Qwen3-ASR) [R08] |
| M09 | **Qwen3-ASR-1.7B** | 阿里 Qwen；2026-01-29 | 1.7B | 同系列大版本；官方已有 SFT 示例 | **主测**；高精度/可改进 | [权重](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) · [代码](https://github.com/QwenLM/Qwen3-ASR) [R08–09] |
| M10 | **FireRedASR-AED-L** | FireRed Team；2025-01 | 1.1B | Attention Encoder-Decoder | 扩展；对比新旧 AED | [权重](https://huggingface.co/FireRedTeam/FireRedASR-AED-L) · [代码](https://github.com/FireRedTeam/FireRedASR) [R10] |
| M11 | **FireRedASR-LLM-L** | FireRed Team；2025-02 | 8.3B | Encoder–Adapter–LLM；另依赖 Qwen2-7B-Instruct | 候补；高资源研究对照 | [权重](https://huggingface.co/FireRedTeam/FireRedASR-LLM-L) · [代码](https://github.com/FireRedTeam/FireRedASR) [R10] |
| M12 | **FireRedASR2-AED** | FireRed Team；2026-02-12 | 未核定 | 第二代 AED；时间戳、置信度 | **主测**；强中文/声学结构可研究 | [权重](https://huggingface.co/FireRedTeam/FireRedASR2-AED) · [代码](https://github.com/FireRedTeam/FireRedASR2S) [R11] |
| M13 | **FireRedASR2-LLM** | FireRed Team；2026-02-25 | 官方称 **8B+** | 第二代 Encoder–Adapter–LLM | 扩展，**满足硬件才测** | [权重](https://huggingface.co/FireRedTeam/FireRedASR2-LLM) · [代码](https://github.com/FireRedTeam/FireRedASR2S) [R11–12] |
| M14 | **GLM-ASR-Nano-2512** | 智谱/Z.ai；2025-12 | 1.5B | 语音编码与生成式解码；面向噪声、弱语音 | **主测**；鲁棒性不同路径 | [权重](https://huggingface.co/zai-org/GLM-ASR-Nano-2512) · [官方代码入口](https://github.com/zai-org/GLM-ASR) [R13] |
| M15 | **Kimi-Audio-7B-Instruct** | Moonshot AI；2025 | 型号名 7B；需核对总参数 | 通用 Audio-LLM，ASR 为众多任务之一 | 候补；较重且非 ASR 专用 | [权重](https://huggingface.co/moonshotai/Kimi-Audio-7B-Instruct) · [代码](https://github.com/MoonshotAI/Kimi-Audio) [R14] |

**技术取舍**：[A] 不把 15 个都下载测试，是为了先覆盖典型架构、参数量级及 2026 年新版本。模型专用度与可解释改进潜力通常比“所有可能的 LLM 语音模型都跑一遍”更适合本课题。`Fun-ASR` 7.7B 商用/非公开的版本不列为必须本地复现实验；商业 API（Seed-ASR、豆包 API、GPT-4o Transcribe 等）不满足**同机测 GPU 显存、可独立微调**的本轮硬条件。Qwen3-ForcedAligner-0.6B 是对齐工具，**不是 ASR 候选主模型** [R08]。

### 1.2 语言、输入、流式、长音频、微调与许可证矩阵

说明：`16k` 指模型原生/常见推理前端或官方示例路径的目标采样率，**需在安装前读取目标 checkpoint 的 processor/config 再确认**；本项目将从 96 kHz 原始 WAV 生成共享 16 kHz 派生音频。`分块` 指管线能力，不能视为原生模型无限长输入。`可工程化` 表示参数可训练但官方没有完整氦氧 LoRA 食谱。每项的最终确认来自相应官方模型卡和代码，不代表已在本机部署。

| ID | 核心中文能力 / 支持范围 | 输入/长音频处理 | 原生流式能力 | 微调可行性证据 | 模型权重许可状态 |
|---|---|---|---|---|---|
| M01 | 中文 + 多语 | 常用 16k；长音频 30s 窗口/重叠分块 | 非真流式；可滚动分块 | 已有 Transformers/PEFT 适配生态；需冻结具体实现 | HF 卡 Apache-2.0，仓库代码许可需分别核对 [R01] |
| M02 | 中文 + 多语 | 同系；分块 | 非真流式 | PEFT 可工程化，解码器缩减需注意 | HF 卡 MIT [R02] |
| M03 | 普通话、粤语、英语、日/韩等 | 常见 16k；**直接模型短句≤30s**，FunASR 可 VAD 分块长音频 | 非自回归低延迟；**不要等同真流式** | 官方提供微调入口 | **FunASR 专用 Model License**；不能直接写 Apache [R03] |
| M04 | 中文普通话、中英混合 | **16k**；长音频依靠 VAD/标点管线 | 使用离线权重：否 | 训练框架可修改 | HF 当前模型卡 Apache-2.0 [R04] |
| M05 | 中文普通话、中英混合 | 16k；在线分块 | **是，独立 streaming checkpoint** | 可工程化 | 独立权重版本/许可需固定后复核 [R05] |
| M06 | 中文/英文/日语，多个汉语方言及口音 | FunASR 输入管线；长音频用 VAD/分块 | 官方称低延迟/流式；**核验具体后端与 chunk API** | 可工程化；确认可训练模块清单 | HF 卡 Apache-2.0 [R06] |
| M07 | 31 语言，包括中文 | 同 M06；具体限制依权重 | 后端须逐项核对 | 可工程化 | HF 卡 Apache-2.0 [R07] |
| M08 | 中文、粤语、英文等 30 语言与方言 | 常见 16k；长音频官方工具支持 | **是；截至调研时流式路径需 vLLM** | 官方有 SFT 目录，可再扩展 LoRA | Apache-2.0 [R08–09] |
| M09 | 同 M08 | 同 M08 | 同 M08 | 官方 SFT，适合多模块 Adapter/LoRA 研究 | Apache-2.0 [R08–09] |
| M10 | 普通话/部分方言/英语 | 官方转换 **16k PCM16 单声道**；上限约 60s | 主要离线 | 旧 AED 有独立结构，需自行补训练 | Apache-2.0 [R10] |
| M11 | 普通话/方言/英语 | 官方 16k PCM16；约 30s 上限 | 主要离线 | LLM/Adapter 可研究，但工程复杂 | Apache-2.0 [R10] |
| M12 | 普通话/20+ 方言口音、英语 | 官方示例 16k PCM16；**AED 最长约 60s** | 系统可低延迟，单模型真流式待证 | 权重与推理开放；**完整官方微调脚本需核验** | Apache-2.0 [R11] |
| M13 | 同 M12 | 官方 16k PCM16；**LLM 最长约 40s** | 以官方后端能力为准 | LLM/声学 Adapter 可研究；大显存 | Apache-2.0 [R12] |
| M14 | 中文、英文、粤语等 | 使用官方 AutoProcessor；采样率读配置 | 真流式和长音频上限待核 | Transformers 参数可训；ASR 专用 SFT/LoRA 成熟度待证 | MIT [R13] |
| M15 | 中文、英文；多任务音频理解 | 专属音频前端；具体限制待核 | 音频生成可分块 ≠ ASR 真流式 | 官方有微调示例 | HF 权重标 MIT；派生部分代码另有 Apache，逐文件复核 [R14] |

**不制造精度和硬件数值**：上述任一模型的 FP16/BF16/FP32 可运行性、峰值 VRAM、原生最大音频长度（未被官方明确限定的模型）、CUDA 兼容性、准确参数量和训练适配覆盖率，在本机 **Smoke Test 后**填写对应 `model_registry.yaml`。如存在 GPU 不支持 BF16 或无法完整加载模型的情况，改用可用精度/量化并明确列入**非同精度实验**，不隐去差异。

### 1.3 官方公开识别性能：明确可引用而不当成氦氧结果

以下是**原发布方自报**的数值，全部来自**普通/公开/特定方言测试集**；仅用于判断候选值得测试，不与本项目零样本实验混成一张成绩表。

| 发布方及实验来源 | 测试任务/口径 | 模型 | 官方披露值 | 解释与限制 |
|---|---|---|---|---|
| FireRedASR2S，2026 [R11] | 4 个普通话公开集合的**逐集合平均 CER** | FireRedASR2-LLM | **2.89%** | 发布方协议、非氦氧、不是合并测试集 CER |
| 同上 | 同上 | FireRedASR2-AED | **3.05%** | 同上；可作为主测动机 |
| 同上 | 同一发布方对比表 | Qwen3-ASR | **3.76%** | **这是 FireRed 团队对 Qwen3 的评测，不是 Qwen 官方自己报的分数**；具体版本/配置须核对 |
| 同上 | 同一发布方对比表 | Fun-ASR | **4.16%** | **不是必然对应 M06 Nano**，不可混作 Nano 数值 |
| FireRedASR2S，2026 [R11] | AISHELL-1 test，CER | FireRedASR2-LLM / AED | **0.64% / 0.57%** | 特定公开集，不代表跨域表现 |
| FireRedASR，2025 [R10] | AISHELL-1 test，CER | FireRedASR-AED-L / LLM-L | **0.55% / 0.76%** | 发布年份及协议不同于 2026 第二代 |
| Qwen3-ASR 官方表 [R08] | AISHELL-2-test，原模型卡**英文总表写 WER** | 0.6B / 1.7B | **3.15 / 2.71** | 中文行是否按 CER 统计须以论文具体定义复核；暂保留官方表头，不擅自改名 CER |
| GLM 官方模型卡 [R13] | 官方跨数据集摘要 | GLM-ASR-Nano-2512 | 有官方性能主张 | 未提供完整统一的逐项配置与本项目指标表，**不抄成氦氧 CER** |
| SenseVoice/Fun-ASR 官方模型卡 [R03,R06] | AISHELL/WenetSpeech 等 | 相应模型 | 见原卡图表 | 一些公开指标是图形或标题为 WER 的多语组合；不从图像猜表格小数位 |

**重要**：没有任何一行是本项目实测；不能据此断言“FireRedASR2 在氦氧环境最优”。普通公开集的口径可能包括是否含标点、ITN、分块、热词与语言先验等。最终科研报告**只用自行统一评测的氦氧 CER 排名**。

### 1.4 入选 8 个主测模型的理由与淘汰条件

| 实验角色 | 主测模型 | 研究假设（不是实测结论） | 预设淘汰/延后条件 |
|---|---|---|---|
| 历史强基线 | M01 Whisper-large-v3 | 已积累 Whisper/LoRA 研发经验；强跨语基准 | 无法单卡装载时按统一精度记录后降级 |
| 轻量端到端 | M03 SenseVoiceSmall | 高效低延迟；声学前端可做轻量适配 | 许可条款与后续成果发布冲突 |
| 经典中文高效 | M04 Paraformer-zh | CIF/NAR 机制易解释；低成本研究对照 | 若特定失真下严重漏字可只保留对照 |
| 新式中文专项 | M06 Fun-ASR-Nano | 800M 量级、普通话和方言覆盖值得验证 | 依赖冲突或运行资源超限 |
| 小型音频 LLM | M08 Qwen3-ASR-0.6B | 较轻的 LLM 类声学适配与长音频支持 | 不符合资源约束时单独说明 |
| 大型音频 LLM | M09 Qwen3-ASR-1.7B | 更强解码先验，官方已有 SFT | 单卡装载不下时高显存阶段进行 |
| 新 AED 强基线 | M12 FireRedASR2-AED | 普通话成绩强，具备多深度声学补偿研究价值 | 微调代码缺失时仍测零样本，不强行认定可 LoRA |
| 不同来源鲁棒模型 | M14 GLM-ASR-Nano | 弱音和复杂环境有官方专门定位 | 环境/官方前端不可稳定复现则移至扩展 |

如果只有**一张 8GB 级显存显卡**，**先运行 M04/M03/M06/M08 和能装载的 M01**；大型模型延期到更大显存 GPU，不采用 CPU/GPU 混合结果冒充同平台 RTF。M13 的 8B+ 版本适合作为**可选精度上限**，不宜强求纳入 8 个主测项目。

---

## 2. 当前氦氧数据集：已知事实、缺口与数据治理

### 2.1 可以确证到什么程度？

依据项目既有 `heliox_vad_alignment_plan.md`（建立于 2026-11-04）中的**文件级盘点** [P]：

| 项目 | 文档所载数值/情况 | 可信边界 |
|---|---|---|
| 本次二期原始数据目录 | `dataset/raw/202606 300米海上饱和数据采集` | 路径来自项目计划，**本报告无法验证当前磁盘状态** |
| 采集工况 | **29** | 工况不必然等同于 29 个唯一深度 |
| 音频数量与时长 | **269 WAV，约 16.05 小时** | 总录音时长 **≠ 真实可标注语音时长** |
| 音频封装 | **单声道 96 kHz** | **135 个 24-bit PCM + 134 个 IEEE float32** |
| 按文件名推测语音 | **195** | 是候选，不是人工确认 |
| 背景/底噪/减压背景 | **56** | 应保留用于误检/鲁棒性试验，不作监督语音 |
| 未知编号音频 | **18** | 说话人、用途未核，暂隔离 |
| 脚本文档 | **27/29 工况发现可读 DOCX** | 118m 未发现文本；300m 有旧 DOC 待转换 |
| 人工逐句边界与文本 | **没有证据表明已完成** | 不能用脚本自动填充为真实逐句转录 |
| 相关旧数据 | `dataset/processed/heliox_data_processed_b1_16k_mono` | 明确属于**另一套原始数据**，严禁误混 |

**数据路径混淆风险** [P/A]：既有代码讨论还涉及 `dataset/processed/heliox_dataset2_processed1/depth_*m/rec_new/` 的派生目录。该目录的实际内容、来源、对齐状态及是否与本次 269 个原始 WAV 一一对应**均未核实**；正式评测以一份有 `source_id`、哈希和 `parent_source_id` 的**只读源清单**为准，绝不可根据 `rec_new` 名称自行认定它是真值评测集。

### 2.2 氦氧环境条件与共变因素

- `depth_m`：保存实际标注的潜水深度，不用目录名外推不存在的深度。
- `pressure_abs` / `pressure_gauge`：区分绝对压强与表压，记录测量来源及单位；若没有实测不以理论近似替代。
- `o2_pct, he_pct, other_gas_pct`：保存**实际记录值**，未知标 `null`，不要根据深度强行反推。
- `session_datetime, dive_id, phase`：保存采集时段和减压阶段；日期与深度可能高度相关。
- `speaker_id, device_id, encoding, noise_type, quality_flag`：环境和设备因素必须同时进入分层结果。

当**深度与气体比例高度共线**时，结果仅称“深度—气体联合工况 CER”，**不能得出‘单独是氦气比例造成了某个 CER 改善’**。可以用混合效应回归/分层分析描述条件关联，但不做无法识别的独立因果推断。

### 2.3 从原始长录音到可信 ASR 片段的必要流程

1. **只读盘点**：列出 `source_id`、源路径、SHA-256、采样率/位深、准确时长、峰值/削波、文件名备注、设备、条件字段；识别根目录/子目录冗余副本。
2. **标注规范小试验**：先约 **5 分钟**连续窗口人工标注：`speech/non_speech/uncertain`、`reading/instruction/conversation`、说话人、时间边界、事件。记录标注员一致性。
3. **扩展 VAD 人工基准**：选 **30–60 分钟**跨浅、中、深和极深条件的连续录音，可再扩为 1–3 小时；抽样应在运行 VAD 前固定，包含静音、开头指令音、噪声、强失真、24-bit 与 float32。
4. **多 VAD 对比**：能量/谱熵基线、WebRTC、Silero、可选 FireRedVAD/pyannote；只在开发子集调阈值、padding 和短静音合并。测**整段语音时长召回率和首尾截断率**，不只看容易检出的片段。
5. **切句**：将连续语音变成适合 ASR 的片段。初始实验网格：静音合并 200–700ms、padding 100–500ms、最大长度 15/20/30s；**参数仅在开发集选择**。
6. **转录—脚本对齐**：将 DOC/DOCX 转为带稳定 `script_id` 的清单；用 ASR 初转写及脚本相似度产生候选，但**人工听写实际说出的文本**，记录 `matched/partial/repeated/unmatched/uncertain`。
7. **两套边界**：保留 `raw_start/end_sec`（人工/VAD 参考边界）与 `export_start/end_sec`（含 padding，用于 ASR）。避免把切分输出当成参考边界。
8. **人工审核/冻结**：音频、文本双审，争议交仲裁；对低信噪、不可辨认和重叠内容打质量标签，形成 `segments_v1.jsonl`、`source_registry.jsonl`、`splits_v1.json`、审查日志及哈希清单。

**主要比较的两个独立榜单**：
- **B1：Oracle/Clean-Seg ASR**：所有模型用**同一套人工确认的片段及实际说出文本**，仅比较模型识别；这是基础模型选型的主榜。
- **B2：End-to-End Pipeline ASR**：所有模型接入**同一份冻结的自动 VAD 和切句方案**，另算端到端 CER、语音漏检和处理时间；不能用 B2 代替 B1 的“模型本体”结论。

### 2.4 统一片段 manifest（建议 JSONL，一行一个音频）

```json
{
  "segment_id": "<stable_id>",
  "source_id": "<original_wav_id>",
  "parent_source_id": "<parent_if_derived>",
  "wav_path": "<read_only_derived_audio_path>",
  "sha256": "<sha256>",
  "source_sha256": "<sha256>",
  "session_id": "<session_id>",
  "dive_id": "<dive_id>",
  "speaker_id": "<speaker_id_or_null>",
  "depth_m": null,
  "oxygen_pct": null,
  "helium_pct": null,
  "pressure_abs_mpa": null,
  "sample_rate_hz": 16000,
  "source_sample_rate_hz": 96000,
  "source_encoding": "<PCM_24_or_FLOAT_32>",
  "start_sec": null,
  "end_sec": null,
  "duration_sec": null,
  "speech_duration_sec": null,
  "role": "reading",
  "text_type": "fixed_or_variable_or_other",
  "script_id": "<id_or_null>",
  "script_text": "<optional_script_text>",
  "spoken_text": "<manually_verified_reference>",
  "alignment_status": "matched",
  "review_status": "double_checked",
  "quality_flag": "ok",
  "source_group_id": "<no_leakage_group>",
  "split": "selection_or_dev_or_final_test",
  "annotation_version": "v1",
  "audio_conversion_version": "v1"
}
```

以上 JSON 是**字段模式示例，不是数据集中的真实样本**。所有数值型未知环境字段用 `null`。正式导出前加入 `channel_count`、重采样软件和版本、峰值/削波、`vad_method`、`reviewer`、审校事件。存储时采用不可变 `manifest_id = SHA256(规范化清单内容)`。

### 2.5 评测集收录、剔除与分组

- **主 ASR 集**：至少人工确认的 `reading` + `spoken_text`；短句中不存在无法确定的词；所有模型有相同音频片段。
- **单独报告**：`conversation/instruction`、部分听不清、重叠语音、纯噪声、未知说话人；这些样本不会被偷偷删去，而是在审查表说明**是否进入 CER 分母及原因**。
- **不可辨认语音**：无可信逐字真值，不进入主 CER，但纳入语音漏检/覆盖率/错误案例统计。
- **纯噪声**：不定义“CER=0”；单独统计幻觉率（输出非空比例）和每小时虚假输出字符数。
- **分组字段**：深度—混合气—压力组合、潜水员、录音日期/场次、设备、码型、`fixed/variable`、语音时长 `[0,3),[3,10),[10,20),[20,30]` 秒（>30s 单列，随长度分布调整）。
- 每个子组均报告 `n_segments / n_ref_chars / speech_hours`。样本太少时写 `insufficient_n` 而不是画出貌似稳定的折线。

### 2.6 数据划分：本项目最需要防的“隐性泄漏”

**原则**：**先按源场次/同源音频组分割，再做 VAD、切句、增强、训练或选型**。同一长 WAV 的任意切片、设备复份、转换版、重叠窗、增强版必须落在同一集合。主测试不允许使用模型预测文本替代人工参考；不得拿选型集重复调第二阶段的超参数。

建议在真实分布审计后按分组约束建立：

| 集合 | 用途 | 建议目标比例（不是既定数据事实） | 可访问规则 |
|---|---|---|---|
| `train` | 第二阶段训练/LoRA | 约 55–65% | 可训练与增强 |
| `dev` | VAD 阈值、预处理和训练超参数 | 约 15–20% | 可反复调参，记录次数 |
| `selection` | 第一阶段对比、筛 2–3 个模型 | 约 10–15% | 只用于模型选择，不用于改参数 |
| `final_test` | 第二阶段及论文最终报告 | 约 10–15% | 一次性冻结盲测，模型定型后才能打开 |

划分比例以**场次/说话人实际覆盖**为准，不强求数学比例以至于使某深度或潜水员完全消失。设立两种额外挑战：**Leave-One-Speaker-Out（未知说话人）**和 **Leave-One-Condition/Depth-Out（未知联合工况）**。若说话人数少，应预先报告每折的样本数和无法同时均衡的变量。固定文本在多组中重复时，额外维护**按脚本句去重的文本留出挑战集**，与“同句跨深度”对照集分开，避免把模型记住训练脚本误认为跨域泛化。

> **两条防泄漏界线**：第一阶段 `selection` 上的零样本结果可以用于确定要训练哪些基础模型，但不能再把这个 `selection` 的最佳 CER 作为论文“最终泛化性能”；第二阶段在 `dev` 上做的所有超参/预处理/深度条件选择，不应碰 `final_test`。

---

## 3. 统一零样本实验协议

### 3.1 协议 A：官方推荐质量模式（公平地测“使用者实际拿到的能力”）

- **唯一音频集、唯一真值**：输入和脚本哈希固定；即使不同模型因架构需处理成不同内部特征，也不得替换片段内容。
- **各模型官方权重 + 官方解码推荐配置**，固定 checkpoint commit、完整配置 JSON、模型加载 API 和工具版本；禁止在氦氧 `selection` 上挑最好的 beam/temperature。
- 用正式的 `language=zh` 或模型特定的语言指定方式（如存在）；另做 `language=auto` 的**独立消融**，不可混在基线里。
- **禁用热词、脚本提示、外接 LM、RAG、词典和人工纠正**；Whisper initial prompt 设为空，不让录音脚本泄漏进模型。
- 禁用为某模型单独微调的预处理；保留官方必须的 resampling/feature normalization；是否有额外 VAD、ITN、标点后处理须完整登记。
- 若某模型 API 默认使用额外 FSMN-VAD/标点模型，**B1 短句主榜关闭非必要的附加模块**；它们属于 B2 流水线榜。统一短句不需要额外对原始语音删静音。
- 生成式模型保持确定性（如 `do_sample=False`、温度策略记录）；若官方路径仍带随机性，设置种子并至少重复预测以确认输出稳定性。

### 3.2 协议 B：统一资源约束模式（公平地测“同一预算下能做到什么”）

- 同一 GPU 型号、驱动、可用显存上限，**Batch Size=1**，单进程独占 GPU，不与下载或其他模型混跑。
- **统一输出目标**：中文逐字转录、不带时间戳/情感/说话人标签。任何必需的特殊 token 只在冻结文本解析器中去除。
- **精度可行性**：优先 FP16；**不强制不支持的模型或显卡用 FP16/BF16**。若使用 FP32/INT8/4-bit/CPU offload，单独一行 `precision/treatment`，不进入严格“同精度 Pareto”主图。
- 解码器 beam=1/greedy 作为可比性辅助视图，但 **NAR、Whisper、Audio-LLM 的 beam=1 并非同一计算语义**。因此 B 是统一**资源预算**，不是声称所有模型“完全同一算法设置”。
- 禁用外部 LM、热词、特定模型声学增强；使用同一音频分段。模型内置 tokenizer 与特征提取器保留。
- 两种协议的数据**分别汇报**；不能把 A 的某模型 CER 和 B 的另一模型 RTF 拼成一对 Pareto 点。

### 3.3 实验矩阵与优先级

| 编号 | 对象 | 主要切分 | 核心产出 | 是否属于第一阶段主榜 |
|---|---|---|---|---|
| E01 | 所有主测模型、同一人工切句集合 | 全部样本 | micro-CER / S,D,I / 完全正确率 | **是** |
| E02 | E01 | 深度—气体工况、说话人 | 每组 micro-CER、Worst-CER、方差/置信区间 | **是** |
| E03 | E01 | 时长、固定/变化文本、设备/编码/噪声 | 鲁棒性分层图 | **是** |
| E04 | E01，Batch 1 | 短/中/长，官方推荐与资源限制 | RTF、P50/P95、显存、平均利用率、加载时间 | **是** |
| E05 | 普通语音独立集合（如有） | 与氦氧相同分组口径 | 域性能差、绝对/相对退化 | 条件性 |
| E06 | 统一 VAD → 切句 → ASR | 同源长录音，人工长时参考 | 完整系统 CER、VAD 漏检、总 RTF | **独立附榜** |
| E07 | `language=auto` vs 强制中文 | 不同深度、弱语音/噪声 | 语言误判率与 CER 差异 | 消融 |
| E08 | 无处理 vs 固定轻量预处理 | 同样片段 | 增强对跨架构的收益与成本 | 后续消融，非零样本原始榜 |
| E09 | 若需真正实时 | 连续输入/包块 | 首字/最终结果延迟、流式准确性 | 独立流式榜 |

**关于“普通语音与氦氧性能下降”**：如果能取得同说话人、同文本、同设备的空气语音，优先做**配对比较**。若只有 AISHELL、Common Voice 等不同来源普通语音，可作“跨数据集差异描述”，**不可把差值纯解释为氦氧气体导致**。

---

## 4. 指标的精确定义、口径、测量方案

### 4.1 中文转录与编辑距离

对每个 `segment_id=i` 的**人工参考** `r_i` 和模型输出 `h_i`，在**同一**归一化版本上使用 Levenshtein 最优对齐，得到替换 `S_i`、删除 `D_i`、插入 `I_i`，`N_i` 是参考长度（字符）。

**全测试集 micro-CER（主指标）**：

\[
\mathrm{CER}_{micro}=\frac{\sum_i(S_i+D_i+I_i)}{\sum_iN_i}\times100\%.
\]

**逐句 CER 平均（只作辅助）**：

\[
\mathrm{CER}_{macro}=\frac1{M}\sum_{i=1}^M\frac{S_i+D_i+I_i}{N_i}\times100\% \quad (N_i>0).
\]

二者不同；长度很短的句子在 `macro` 中权重大，在 `micro` 中按字数自然加权。空参考文本不参加 CER 分母，转入独立的**幻觉/非语音输出率**统计。插入可能使单句 CER **超过 100%**，不能擅自截断为 100%。

\[
\mathrm{SubRate}=\frac{\sum S_i}{\sum N_i},\quad
\mathrm{DelRate}=\frac{\sum D_i}{\sum N_i},\quad
\mathrm{InsRate}=\frac{\sum I_i}{\sum N_i}.
\]

三率之和等于 micro-CER（若同一编辑距离回溯和同一分母）。最优编辑路径**可能不唯一**：必须固定对齐工具版本、S/D/I 的**tie-break** 规则；CER 本身不依赖 tie-break，但 S/D/I 分解会受其影响。

句错误率（Sentence Error Rate，本文简写 **SentER**，避免与语音情感识别 SER 混淆）：

\[
\mathrm{SentER}=\frac{\#\{i:h_i\ne r_i\}}{M},\quad
\mathrm{ExactMatch}=1-\mathrm{SentER}.
\]

**注意**：“完全正确识别句子的比例”与 SentER 互补，不是一个新的独立排名维度；整句全对与否按**归一化字符串完全一致**判断。

**中文标准化策略 `zh_cer_v1`**：全角转半角、Unicode NFKC（须检查其对特殊专业符号的影响）、简繁转换为简体（指定 OpenCC 版本）、统一去标点和空白、去除音频事件标签、控制英文大小写；**不能只对假设/真值中的一方做转换**。数字 `12/十二`、`0/零` 必须选择一套**事先冻结的 deterministic ITN 规则**；不得临时人工修正某个模型。若不确定数字读法，主榜可同时给 `strict`（不合并数字口径）和 `canonical`（规则统一）两个指标，并公开样例。对于中文与夹杂英文，主 CER 采用 Unicode **字符**序列；另附加按中文字符和英文词混合 tokenize 的 `mixed_token_error`，不得改称为同一个 CER。

**工程测试用例**：`你好`→`你好` CER=0；`你好`→`你` D=1,CER=50%；`你好`→`你好啊` I=1,CER=50%；`你好`→`再见` S=2,CER=100%；`你好`→`你好世界` I=2,CER=100%。这些是指标**单元测试示例**，不是 ASR 实验结果。

### 4.2 推理效率

对于音频原始有效时长 `d_i`、测量时段 `t_i`：

\[
\mathrm{RTF}_{dataset}=\frac{\sum_i t_i}{\sum_i d_i},\qquad
\mathrm{Throughput}_{audio\text{-}h/h}=\frac{\sum_i d_i}{\sum_i t_i}=\mathrm{RTF}_{dataset}^{-1}.
\]

统一以输入音频（含合理 padding）的**实际采样点数/采样率**计算 `d_i`，不是参考文本字符数。若音频数据集总时长分母中存在大量静音，必须另列 `speech_RTF`，避免“静音多使 RTF 好看”。

**时间阶段**（全部由程序明确打点）：

| 指标 | 起止点 | 意义 |
|---|---|---|
| `load_s` | 权重文件载入 + 模型初始化直到可识别 | 冷启动；另量 CUDA/context 构建成本 |
| `decode_io_s` | 音频读盘、解码 WAV 到浮点数组 | I/O 成本，可分缓存热/冷 |
| `frontend_s` | 重采样（如有）与本征特征提取器 | 前端成本 |
| `model_compute_s` | 输入已就绪到 GPU 完成解码（含内部特征与 token 解码，需声明边界） | 纯推理近似；准确范围依模型 |
| `postprocess_s` | 取字符串、去特殊 token、标点/ITN | 后端成本 |
| `e2e_s` | **音频路径进入统一推理调用**直到返回完整转录文本 | 最主要的实际使用 RTF |
| `latency_p50/p95` | 各样本 `e2e_s` 的分位数 | 请求尾延迟（受时长强烈影响） |
| `first_token_latency_s` | 流式任务单独定义 | 仅适用于流式模型，不以离线指标代替 |

**测时约束**：各模型先加载、进行不少于 5 条/若干次 warm-up（固定音频列表，在记录外完成），`torch.cuda.synchronize()` 在 GPU 任务开始前后调用，GPU 异步执行否则会使时间虚低。正式短句队列**每个模型至少 3 次独立重复测量**（必要时 5 次），顺序/样本集固定；报告 `RTF_dataset` 的各 run 均值 ± 标准差，并保存每条音频每个 run 的 wall time。固定 batch=1，无跨样本预取；单独测 batch=4/8 或 vLLM 并发，不可混入 batch=1 结果。

`P50/P95` 对长度敏感，因此**分别统计 0–3、3–10、10–20、20–30s**。单位时间可处理的音频小时数是吞吐**理论工作量定义**，不是保证某套服务在高并发下的实际 SLA。

### 4.3 GPU/CPU 资源消耗

| 指标 | 具体测法 | 主表统计口径与注意事项 |
|---|---|---|
| 权重大小 | 模型文件 `.safetensors/.pt/.bin` 实际字节合计 | 不等于驻留 GPU 内存；标明是否含额外语义/语言模型 |
| 参数量 | 加载后 `sum(p.numel() for p in model.parameters())` | 共享权重防重复；大模型子组件分别统计 |
| 峰值已分配 GPU 显存 | `torch.cuda.reset_peak_memory_stats(); torch.cuda.max_memory_allocated()` | 仅统计当前 PyTorch allocator；初始化占用与增量分开 |
| PyTorch reserved 峰值 | `torch.cuda.max_memory_reserved()` | CUDA caching allocator 保留内存不等于活跃张量 |
| GPU 进程显存/全卡显存 | NVML 按 PID / 全卡 `used`，测试前读基线 | 包含 CUDA context、框架缓冲；**有别于 allocated** |
| GPU 平均显存使用量 | NVML 用 50–100ms 采样；同时记录采样最值/平均/标准差 | polling 对极短峰值可能采不到；标明采样间隔 |
| 显存占用率 | `process_memory_used / total_GPU_memory ×100%` | 与 GPU **计算利用率**不是一个概念 |
| GPU 计算利用率 | NVML `utilization.gpu` 时序均值 | 采样窗口和实际任务需对齐；不可解释为 FLOPS 利用率 |
| CPU RSS/USS | `psutil` 监控主进程及需要时子进程 | 分别报告模型进程及外部转换进程 |
| 功耗 | NVML power 的时序积分 `energy_J≈Σpower_W×Δt` | 必须扣除基线并声明仪器、采样限制；可选 |

**测量实务**：每次 GPU 只运行一个 ASR worker，先记录 `gpu_mem_baseline_mb`，再记录`after_load_mb`、`peak_infer_mb`。`peak_infer_mb` 必须同时保留 NVML 和 PyTorch 指标，不能从其中一种推断另一种。对于非 PyTorch/vLLM/TensorRT backend，PyTorch allocator 可能为零，**NVML/设备级统计优先**。结束 worker 后确认 GPU 恢复接近空闲，避免多个模型进程干扰。

### 4.4 鲁棒性和统计置信度

对分组 `g` 按**该组全部字符**算 `CER_g`；`WorstDepthCER=max_g(CER_g)`、`WorstSpeakerCER=max_s(CER_s)`，同时必须显示各组的分母 `N_chars`，防止一个只有几句话的组支配 worst。建议附 `CER_p90_across_groups`、`range`、标准差或组间四分位距；说话人组数很少时不主张假定正态。

普通 vs 氦氧：`ΔCER_pp = CER_heliox − CER_air`（**百分点**）；`relative_degradation = (CER_heliox − CER_air)/max(CER_air, ε)`，当 `CER_air` 近零不报告容易爆炸的相对比值。若只有不同文本/说话人普通语音，这只是**不同数据集性能差异**。

**统计建议**：
- 整体 CER 的 95% CI 推荐**按同源录音/场次（或潜水员）为簇做 Bootstrap**（例如 1,000–2,000 次），而不是把各字符当完全独立样本。
- 两个模型的差异做**配对簇 Bootstrap**，抽相同原始分组，报告 `ΔCER` 及区间；必要时带 Holm 多重比较校正。
- 深度、气体、时间、设备共同变化时，以分层表和条件关联模型为主；仅在设计允许时探索多变量回归。
- 若固定文本大量复述，提供“所有句子”的微平均、按**唯一文本**加权的辅助指标、按场次加权指标，解释估计目标不同。

### 4.5 长录音 VAD 错误不能被 CER 掩盖

除了 B1 的人工切句 CER，B2 必须记录：`speech_duration_recall`、完全漏掉的人工语句数量、首音节/尾音节截断率、导出的无用静音时长、切句错误类型、纯背景音幻觉字符率、端到端墙钟 RTF；若切句改变句子数量，优先在同一长录音整体时间顺序拼接参考与转写，再算**recording-level CER**，同时人工检验重复、漏句。仅在自动 VAD 检出的音频上算 CER 会隐藏系统性漏检。

---

## 5. 完整数据记录表模板（**不填实验结果**）

约定：`—` 表示待测；`N/A` 表示该条件不适用；正式表格以 CSV/Parquet 自动生成，**不要手工复制指标**。

### T1. 模型注册表

| model_id | checkpoint + commit | 发布方/日期 | 架构/参数量 | 语言/采样率 | 离线/流式/长录音 | 训练/PEFT | 权重许可证 | 官方链接 |
|---|---|---|---|---|---|---|---|---|
| `<id>` | `<revision>` | `<org/date>` | `<arch/params>` | `<lang/sr>` | `<mode>` | `<support>` | `<license>` | `<URL>` |

### T2. 整体识别性能（主榜 B1）

| model_id | protocol | n_segments | n_chars | micro-CER % | macro-CER % | Sub % | Del % | Ins % | SentER % | ExactMatch % | CI95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `<id>` | A/B | — | — | — | — | — | — | — | — | — | — |

### T3. 深度—气体联合工况 CER

| condition_id | depth_m | O2 % | He % | n_segments | n_chars | model_id | CER % | Sub % | Del % | Ins % | CI95 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| `<condition>` | — | — | — | — | — | `<id>` | — | — | — | — | — |

### T4. 说话人、时长与文本类型识别表

| model_id | grouping_axis | group_value | n_segments | speech_hours | n_chars | CER % | CI95 | worst_group_flag |
|---|---|---|---:|---:|---:|---:|---|---|
| `<id>` | speaker/depth/duration/text_type/device | `<value>` | — | — | — | — | — | — |

### T5. 推理性能表（每模型、每协议、每独立 run 一行）

| model_id | protocol | GPU | precision | batch | run_id | load_s | e2e_RTF | compute_RTF | P50_ms | P95_ms | audio_h_per_h | run_status |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `<id>` | A/B | `<device>` | `<dtype>` | 1 | `<run>` | — | — | — | — | — | — | — |

### T6. 资源消耗表

| model_id | protocol | total_params | weights_GB | peak_allocated_MB | peak_reserved_MB | NVML_peak_process_MB | NVML_avg_process_MB | GPU_util_avg_% | CPU_RSS_peak_MB | energy_J | measurement_window |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `<id>` | A/B | — | — | — | — | — | — | — | — | — | `<scope>` |

### T7. 选型决策 / 研究潜力表

| model_id | CER_rank | worst_depth_rank | RTF_rank | peak_VRAM_rank | trainability_evidence | adaptation_cost | license_risk | Pareto | weighted_score | keep_for_phase2 | reason |
|---|---:|---:|---:|---:|---|---|---|---|---:|---|---|
| `<id>` | — | — | — | — | `<O/E/U>` | — | — | — | — | — | — |

### T8. 额外必要的系统错误表

| model_id | source_id | reference_speech_s | detected_speech_s | miss_speech_s | false_alarm_s | wholly_missed_utterances | chopped_initial | chopped_final | e2e_recording_CER | hallucinations_per_hour |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `<id>` | `<source>` | — | — | — | — | — | — | — | — | — |

### 5.1 绘图规范：图形用于阐明“为什么”而非装饰

1. **全模型 micro-CER 柱状图**：纵轴 CER%、横轴模型；带**簇 Bootstrap CI**。按同协议同精度分别绘制，横线可以为旧参考**但明确不同数据不可比较**。
2. **深度—联合条件 CER 折线**：横轴实际 `depth_m`，纵轴 CER，颜色区分模型；标注各深度的 O₂%、样本量；只在实际存在的深度画点，不对缺失深度插值。
3. **模型×工况热力图**：行模型、列 `condition_id`，填 CER；格内附 `n_chars` 或对低样本标斜纹。条件顺序可按深度，再按日期/设备。
4. **CER vs RTF 散点**：同协议同 GPU；x=`dataset_e2e_RTF`（对数轴可选），y=`micro_CER`，点大小表示权重或 VRAM；标注 Pareto 非支配点。
5. **CER vs 峰值进程显存散点**：优先 NVML 进程显存（MB），不能与 allocated 混同；量化/CPU offload 标不同形状。
6. **三维折中图 / 双二维 Pareto 图**：`CER`, `RTF`, `PeakVRAM` 均为“越小越好”。只在**同一约束条件**下求前沿。
7. **S/D/I 堆叠柱图**：按共同参考字符数作标准化率；不能把某模型句数多、另一个少造成的分母变化藏起来。
8. **补充图**：CER 按说话人箱线/条形图、固定 vs 变化文本成对组图、CER–时长曲线、噪声独立幻觉率图、B1/B2 CER 差值、校准后模型前后错误案例的频谱/共振峰可视化。

图形导出 `PNG/SVG + plot_config.json + source_table.csv`，保存 `manifest_hash`、模型 SHA 和评测脚本 commit。图标题注明 `B1/B2`、协议 `A/B`、是否零样本及统计单位。

---

## 6. 基础模型选择：Pareto + 科研价值双目标

### 6.1 三目标 Pareto 定义

给模型 `m` 定义向量 `x_m=(CER_m, RTF_m, VRAM_m)`（各项越小越好）。若模型 `a` 各维**不差于** `b`，且至少一维严格更好，则称 `a` 支配 `b`。只在**相同 GPU、同一协议/精度、同一片段集合及负载**上计算前沿，不满足硬资源限制的模型不与满足限制者强比。

应分别输出：
- **最小 CER**（识别优先）：可能是较大生成式模型；待实测。
- **最小 RTF**（效率优先）：可能是非自回归模型；待实测。
- **CER–RTF–显存折中**：Pareto 前沿内再结合稳健性选择。
- **科研最可改进**：还须考虑可训练模块、训练成本、声学特征可访问性、代码许可和复现难度；不等于 CER 最小者。

### 6.2 多指标打分（仅为预注册建议，不是结果）

定义每个原始指标经**固定方向、分位范围和异常值规则**变为 0–100（好为高），例如：

\[
\mathrm{Score}_m=0.35A_m+0.20R_m+0.15T_m+0.10M_m+0.15F_m+0.05E_m,
\]

- `A` = 整体 CER 得分；`R` = 最差深度和最差说话人稳健得分；`T` = RTF；`M` = 显存；`F` = 微调可行性/可修改性/成本；`E` = 开源生态/许可证。
- 这些**权重只是起始设计**。同时做敏感性分析：把准确性权重在 0.25–0.50 之间变动，检查排序是否稳定；不许把指标作单独归一化后解释成“物理意义相同”。
- 先做硬性门槛（可运行、合法使用、权重可获取、音频无批量失败），然后打分。`trainability_evidence` 建议三档：`O=官方已给训练代码`、`E=可自行工程改造`、`U=未验证`。
- 小样本条件使用 **worst-group CER 的上置信界**作为更稳妥的辅助决策，避免过度优化 noisy 最差组。

### 6.3 最终保留 2–3 个的建议

**在未测试时的“研究组合”**：
1. **一个高性能 Audio-LLM**：暂以 Qwen3-ASR-1.7B 为优先验证对象；官方已有 SFT [R09]。如果 FireRedASR2-LLM 的 CER 优势显著且训练资源充裕，可更换。
2. **一个可修改的声学/非自回归模型**：在 SenseVoiceSmall、Paraformer-zh、FireRedASR2-AED 中按真实 CER、低层特征可用性和训练代码成熟度选。
3. **一个中小型性能折中模型**：在 Qwen3-ASR-0.6B、Fun-ASR-Nano、GLM-ASR-Nano 中选，力求形成不同架构、显存等级和创新切入点。

不建议**同时只保留两款几乎相同架构的 LLM**：尽管有利于刷分，却降低论文关于氦氧声学适配机制的多样性。

---

## 7. 第二阶段研究路线：对应模型、难度、风险及消融

| 方案 | 优先适用 | 核心实现 | 难度（相对） | 科研价值与必须控制的风险 |
|---|---|---|---|---|
| B0 冻结模型零样本 | 全部主测 | 预训练权重、无氦氧梯度更新 | 低 | 唯一真实的原始跨域比较基线 |
| B1 监督全参微调 | M03/M04 等资源可承受模型 | 训练集真实转录 + dev 早停 | 中–高 | 可给精度上限；小数据过拟合、说话人泄漏 |
| B2 LoRA | M01/M08/M09/M14，M06 需核对架构 | 选择注意力 `q/v`、投影/decoder，报告 rank、alpha 和可训练参数 | 中 | 低成本适配；**仅改 decoder 可能无法修正共振峰漂移** |
| B3 Acoustic Adapter | M03/M04/M12 或 Audio-LLM 声学 encoder | 冻结主体，前端/高层插入 bottleneck adapter | 中–高 | 可分析声学域迁移；结构侵入与原模型质量回退 |
| B4 共振峰/谱补偿 | 全部作输入域增强 | 基于 LPC/谱包络估计的可逆/弱变形映射，多策略对比 | 高 | 物理解释强，但错误补偿可能破坏辅音和音高；**不能一律缩放整个频轴** |
| B5 条件引导适配 | 带条件特征的 encoder 或小门控器 | 深度、氧比例、压力作为 embedding → FiLM/Adapter/门控 | 高 | **深度和气体共线**，需未知工况测试、缺失元数据与条件打乱消融 |
| B6 多工况稳健学习 | 2–3 个基础模型 | 工况均衡 sampling、group-DRO/最差组约束 | 中 | 关注 worst-group；牺牲总体 CER 的取舍必须量化 |
| B7 物理约束增强 | 声学特征和端到端模型 | 保持时长/文本不变的谱包络扰动、噪声/通道模拟 | 高 | 要验证增强近似真实氦氧声学，不可凭简单 pitch-shift 宣称真实模拟 |
| B8 未知说话人/深度迁移 | 全部候选中的 2–3 个 | LOSO、留一联合工况、极端深度挑战集 | 中 | 测真正泛化；不能让同一句源 WAV 的增强版出现在两边 |

**建议顺序**：在挑出的 2–3 个模型上先比较 `zero-shot → simple supervised/LoRA → acoustic-adapter → depth-conditioned adapter`；然后做单因素消融和组合。预注册至少这些对比：`no depth metadata` / `true metadata` / `shuffled metadata` / `missing metadata`，以及 `seen/unseen speaker`、`seen/unseen depth`。最好另外测补偿后的信号保真度、共振峰移动范围和 ASR CER 的相关性，而不是只报告模型分数。

**科研落点建议**：[A] 优先尝试**声学编码器附近的工况条件适配**，因为氦氧影响声道共振与谱包络，单靠语言模型更强可能只是靠语义猜句子。为排除“背固定朗读文本”的假象，固定与变化文本结果必须分开，变化文本及文本留出挑战尤为重要。

---

## 8. 实验工程：统一代码、模型隔离、复现与异常处理

### 8.1 硬件和软件原则

- **首选** Linux + NVIDIA GPU + CUDA 兼容的 PyTorch，尽量有 **≥24GB VRAM** 以覆盖更多 1–2B/大序列模型；若只有 8GB 级 GPU，先做小模型并把大模型标记 `not_runnable_under_budget`。显存配置仅是**预算建议**而非官方最低要求。
- NVIDIA driver、CUDA runtime、cuDNN、PyTorch、`transformers`、`funasr`、`qwen-asr`、`ffmpeg/sox`、`opencc`、`jiwer`、`psutil`、`pynvml` 及 GPU 型号都在每次 `run_meta.json` 记录。
- **每个模型一套环境**，禁止用一个 `pip install -U transformers` 破坏其它模型。推荐 `conda`/`uv` + `requirements.lock` 或独立 Docker image；记录容器镜像 digest、模型权重 commit SHA。
- **禁止运行时隐形下载权重**：先离线验 checkpoint 完整性并缓存到 `models_cache`；每次评测设置离线加载，确保“下载速度”不计入加载时间。
- FP16 是首选可比精度，但不能跨不支持的 GPU 一概规定 BF16；模型显存溢出与量化失败要作为结果记录。

### 8.2 推荐项目目录（全部新增目录，不动既有原始集）

```text
heliox_asr_benchmark/
├── README.md
├── configs/
│   ├── dataset_v1.yaml
│   ├── normalization_zh_cer_v1.yaml
│   ├── model_registry.yaml
│   ├── protocols_a_official.yaml
│   └── protocols_b_budget.yaml
├── manifests/
│   ├── source_registry.jsonl
│   ├── selection_v1.jsonl
│   ├── dev_v1.jsonl
│   ├── final_test_v1.jsonl
│   └── split_audit.json
├── adapters/
│   ├── base.py
│   ├── whisper_backend.py
│   ├── funasr_backend.py
│   ├── qwen3_asr_backend.py
│   ├── firered_backend.py
│   └── glm_backend.py
├── scripts/
│   ├── audit_dataset.py
│   ├── run_worker.py
│   ├── run_benchmark.py
│   ├── normalize_text.py
│   ├── score_asr.py
│   ├── monitor_resources.py
│   ├── summarize_results.py
│   ├── plot_results.py
│   └── check_leakage.py
├── tests/
│   ├── test_normalization.py
│   ├── test_cer.py
│   ├── test_resource_timer.py
│   └── test_manifest_integrity.py
├── envs/
│   ├── whisper.lock
│   ├── funasr.lock
│   ├── qwen3.lock
│   ├── firered.lock
│   └── glm.lock
├── results/
│   └── <benchmark_version>/<model_id>/<protocol>/<run_id>/
│       ├── predictions.jsonl
│       ├── per_utterance.csv
│       ├── telemetry.csv
│       ├── run_meta.json
│       ├── errors.jsonl
│       └── _SUCCESS
└── reports/
    ├── tables/
    └── figures/
```

`<...>` 表示**目录模板占位符**；上面这些脚本尚未创建，下一阶段按此实现。`dataset/vad_processing/` 中的 VAD 标注/派生音频继续独立保留，基准工程只引用**只读路径**。

### 8.3 统一推理接口与多环境 Worker（接口草案）

主调度器只负责 manifest、计时、指标和日志，不直接 import 五种依赖冲突的 ASR 框架。每个模型在自己虚拟环境/容器中启动**一个长期驻留 worker**，接收 JSONL 请求并返回 JSONL 回应；加载模型只做一次。建议协议如下：

```python
# adapters/base.py（设计草案，非当前已有代码）
from typing import Protocol
import numpy as np

class ASRBackend(Protocol):
    def load(self, model_path: str, device: str, precision: str, config: dict) -> None: ...
    def transcribe(self, waveform: np.ndarray, sample_rate: int,
                   language: str = "zh") -> dict: ...
    def metadata(self) -> dict: ...
    def close(self) -> None: ...

# request
# {"segment_id":"...","wav_path":"...","language":"zh","config_hash":"..."}
# response
# {"segment_id":"...","text_raw":"...","t_frontend_s":null,
#  "t_infer_s":null,"t_post_s":null,"status":"ok","error":null}
```

**计时的统一边界优先于接口函数具体命名**：由主调度器发起 `transcribe()` 调用前后读 monotonic wall timer；如果 worker 为跨进程通信，需要分别测 `IPC wall` 和 worker 内部计时。模型可接受 `(waveform,sr)` 也可能只接受本地 WAV 路径，因此 adapter 必须声明 `input_mode`，不可为了接口统一悄悄把 I/O 时间从某模型中排除。所有模型输出同时保存 `text_raw`、`text_normalized`；不把归一化后的文字反写成原始预测。

### 8.4 测时与显存的核心代码骨架

```python
# Linux CUDA/PyTorch 版本示意；其它后端同时采集 NVML
import time
import torch


def synchronize_cuda(device: str):
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_request(model_call, device="cuda:0"):
    synchronize_cuda(device)
    t0 = time.perf_counter()
    output = model_call()
    synchronize_cuda(device)
    elapsed_s = time.perf_counter() - t0
    return output, elapsed_s


def measure_pytorch_peak(model_call, device="cuda:0"):
    # 须先记录模型加载后的 baseline；这里只测本阶段 allocator 的峰值
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    result, elapsed = measure_request(model_call, device)
    alloc_bytes = torch.cuda.max_memory_allocated(device)
    reserved_bytes = torch.cuda.max_memory_reserved(device)
    return result, elapsed, alloc_bytes, reserved_bytes
```

`max_memory_allocated()` 统计的是**整个进程从 reset 后的峰值 allocator 使用量**（通常含常驻模型参数），不是单条请求“增量”；若要测增量同时记录请求前的 `memory_allocated` 并计算差值，二者都报告。为监测 PyTorch 之外的显存，用 NVML 独立线程/进程**按 GPU UUID + PID**采样，并包含显存基线与进程峰值。不能只抓 `nvidia-smi` 某瞬间的截图作为峰值依据。vLLM 的显存预分配需单独说明；“模型加载后占很大显存”未必代表推理过程中使用了这么多活跃张量。

### 8.5 统一文本打分：最小可测试实现思路

```python
# score_asr.py 的关键逻辑示例；输入应先经同一个 normalize_zh_v1()
from jiwer import process_characters


def score_corpus(refs: list[str], hyps: list[str]):
    assert len(refs) == len(hyps)
    pairs = [(r, h) for r, h in zip(refs, hyps) if len(r) > 0]
    if not pairs:
        raise ValueError("No nonempty references")
    out = process_characters([r for r, _ in pairs], [h for _, h in pairs])
    n = out.hits + out.substitutions + out.deletions
    assert n > 0
    return {
        "CER": (out.substitutions + out.deletions + out.insertions) / n,
        "SubRate": out.substitutions / n,
        "DelRate": out.deletions / n,
        "InsRate": out.insertions / n,
        "n_ref_chars": n,
        "n_scored_segments": len(pairs),
        "SentER": sum(r != h for r, h in pairs) / len(pairs),
    }
```

**重要工程校验**：由于不同 `jiwer` 版本和输入表示可能对空串、列表边界和字符变换定义不同，固定版本后通过人工单元测试**核对句子边界不会被意外跨句对齐**；若未通过，则逐句计算 S/D/I 后再求和。`normalize_zh_v1()` 中的简繁、数字、标点处理应独立测试，有**参考和预测完全对称**的单元测试。不要将 `WER` 库默认词级切分直接标成中文 `CER`。

### 8.6 执行命令示意（拟建脚本，**当前不可直接运行**）

```bash
# 仅展示拟开发命令，不会被本报告执行
python scripts/audit_dataset.py --manifest manifests/source_registry.jsonl --read-only
python scripts/check_leakage.py --splits manifests/split_audit.json --fail-on-overlap
python scripts/run_benchmark.py --manifest manifests/selection_v1.jsonl \
  --model-registry configs/model_registry.yaml --protocol configs/protocols_a_official.yaml \
  --model-id qwen3_asr_06b --repeats 3 --resume
python scripts/summarize_results.py --results results/ --output reports/tables/
python scripts/plot_results.py --tables reports/tables/ --output reports/figures/
```

**部署步骤**：按官方文档下载对应权重的**精确 commit**；完成每个环境的只读推理烟雾测试；新建统一 adapter；运行 `tests/`；检查 GPU 驻留独占；取 5–10 条人工真值样本做**仅为逻辑验收**的试运行；最后才开启主榜批量评测。

### 8.7 自动化、断点续跑和失败处理

- `experiment_key = SHA256(manifest_hash + model_revision + protocol_hash + normalization_hash + code_commit + env_lock_hash)`，由调度器判断是否可以复用旧预测。
- 按 `segment_id × run_id` 持久化结果；**每条 JSONL 追加式写入和 flush**，完成后以 `_SUCCESS` 原子写入标记。失败记录 `status/error_type/traceback/gpu_state`；下次按失败队列重跑，不重复成功任务。
- 段级内容 hash、同源跨 split、重复脚本句与时间区间重叠均在启动前拦截。遇到音频损坏、超长、空音、OOM、模型卡住时不静默忽略：产生 `errors.jsonl`，同时报告每模型**失败率**和失败样本集合。
- **主 CER 的模型失败处理**：无法成功输出的目标语音必须有统一预注册政策（例如记**整句删除**并另报 success-only CER），不可只剔除失败句制造低 CER；OOM 这类平台不可运行同时在资源门槛中判失败。
- 设置每条音频超时；超时 worker 重启且记录冷启动，不把重启时间计入正常稳态 RTF；GPU OOM 后建议重建进程。
- 对延迟/显存测试优先使用每个模型独立子进程清理 CUDA 缓存/上下文；保存 GPU 静态信息、进程 PID、精度、量化、worker 日志。
- 所有输出要带 `manifest_sha256`、`model_revision`、`git_commit`、`env_digest`、`seed`、`run_id`、`protocol`，冻结评测后的数据不可手动覆写。

---

## 9. 推荐执行路线与验收门槛

| 步骤 | 工作 | 可审计交付物 | 进入下一步的门槛 |
|---|---|---|---|
| P0 | 确认当前实际数据盘、可读取原始数据和版本；检查旧派生目录关系 | `source_registry`, duplicate report, format audit | 269 WAV 等历史统计**重新核验**，不一致则解释 |
| P1 | 建立人工标注规范、5 分钟试标、30–60 分钟 VAD 基准 | TextGrid/JSONL、双人审校日志 | 界定漏检、模糊语音及角色标签 |
| P2 | 试验 VAD/切句/脚本对齐，不使用待测 ASR 的预测“偷换真值” | `segments_v1`, conversion hashes, VAD report | 每条入选参考文本都可回溯到人耳核验 |
| P3 | 以源录音/场次为单位冻结 train/dev/selection/final | `splits_v1.json`, leakage audit, `manifest_hash` | 同源 WAV/窗口/增强无交叉 |
| P4 | 8 个主测模型独立安装、单句推理/单元测试 | `model_registry`, env locks, smoke logs | 所有失败与超时有可追踪原因 |
| P5 | 选型集协议 A/B、每模型重复资源测量、分组 CER | T1–T8、raw predictions、置信区间、图 | 主榜共同样本、共同预处理、有失败统计 |
| P6 | Pareto + 敏感性分析，保留 2–3 个第二阶段模型 | 决策表、保留/淘汰原因及资源预算 | 选型决策可复现，冻结最终测试未接触 |
| P7 | LoRA/Adapter/条件自适应，未知说话人与未知工况验证 | 消融、置信区间、错误分析 | dev 调参结束，最终模型 checkpoint 固定 |
| P8 | 一次性 final test + 长音频流水线 B2 测试 | 论文主结果表、模型卡、可复现实验包 | final_test 没有被用于选择配置 |

**暂停点**：如果 P1–P3 未完成，**允许先开发模型 adapter 和测试采样率/内存代码**，但**不发布“正式氦氧模型排名”**。宁可在真实可信的 1–3 小时测试子集上得出有价值的 CER，也不要把未经人工对齐的十几个小时全拿来排名。

---

## 10. 需要实际核验而不能在调研阶段填数的事项清单

- [ ] 当前磁盘实际是否仍为 29 工况、269 WAV、约 16.05 小时；哪些源已被删除/补充/复制？
- [ ] 二期录音能可靠确认的**说话人数量、场次、设备、工况比例、可用语音时长**各是多少？
- [ ] 现有 `rec_new` 切片是否和原始 96k WAV 有可追溯来源？是否有人耳校对？
- [ ] 脚本 DOC/DOCX 与实际朗读的漏读、改词、重读占比？
- [ ] 固定/变化文本是否在不同场次高度重复，从而影响脚本留出？
- [ ] 上述候选的**具体 checkpoint commit、实际参数、许可证、采样率、长音频上限、是否支持官方训练**是否复核？
- [ ] 当前 GPU 型号、显存、Driver、CUDA、运行环境，以及是否有第二张大显存 GPU？
- [ ] 每个模型的 **CER、RTF、P50/P95、模型加载时间、CPU RSS、GPU allocated/reserved/NVML、功耗**（均未测）？
- [ ] 任何模型在特定工况下有没有输出语言错误、重复句、标点幻觉、空预测、OOM？
- [ ] 普通空气数据是否和氦氧数据形成同说话人/同文本配对，而非来自完全不同公开数据集？

---

## 11. 官方来源与核验链接

访问/检索时间：**2026-11-27**。除特别说明外，链接指向**官方发布者的模型仓库、代码或论文**。仓库 `main` 可能日后更新；执行实验应保存当前确定的 commit SHA（本调研未克隆仓库，故不捏造 commit）。

| 引用 | 来源 | 主要支撑范围 |
|---|---|---|
| [R01] | [OpenAI Whisper 官方 GitHub](https://github.com/openai/whisper)、[Whisper large-v3 模型卡](https://huggingface.co/openai/whisper-large-v3)、[官方 model card](https://github.com/openai/whisper/blob/main/model-card.md) | 发布时间、模型、参数及官方使用说明 |
| [R02] | [Whisper large-v3-turbo 模型卡](https://huggingface.co/openai/whisper-large-v3-turbo)、[官方 Turbo 发布讨论](https://github.com/openai/whisper/discussions/2363) | 809M 和精简 Decoder |
| [R03] | [SenseVoiceSmall 模型卡](https://huggingface.co/FunAudioLLM/SenseVoiceSmall)、[SenseVoice 代码](https://github.com/QwenAudio/SenseVoice)、[FunASR 模型许可](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE)、[技术论文](https://arxiv.org/abs/2407.04051) | 234M、语言、ASR/情感/事件任务、VAD 分块与许可证 |
| [R04] | [Paraformer-zh 模型卡](https://huggingface.co/funasr/paraformer-zh)、[FunASR](https://github.com/modelscope/FunASR)、[Paraformer 论文](https://arxiv.org/abs/2206.08317) | 220M、16k、非自回归与可部署路径 |
| [R05] | [Paraformer streaming 独立模型卡](https://huggingface.co/funasr/paraformer-zh-streaming) | 在线权重与独立流式方案 |
| [R06] | [Fun-ASR-Nano-2512 官方模型卡](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512)、[FunASR 代码和模型矩阵](https://github.com/modelscope/FunASR)、[Fun-ASR 官方仓库](https://github.com/QwenAudio/Fun-ASR) | 800M、专项多语与中文方言支持、部署 |
| [R07] | [Fun-ASR-MLT-Nano-2512 官方模型卡](https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512) | 31 语种、800M |
| [R08] | [Qwen3-ASR 官方仓库](https://github.com/QwenLM/Qwen3-ASR)、[0.6B 模型卡](https://huggingface.co/Qwen/Qwen3-ASR-0.6B)、[1.7B 模型卡](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)、[技术报告](https://arxiv.org/abs/2601.21337) | 2026-01-29 发布、语言、长音频、流式与官方公开测试表 |
| [R09] | [Qwen3-ASR 官方微调目录](https://github.com/QwenLM/Qwen3-ASR/tree/main/finetuning)、[SFT 使用说明](https://github.com/QwenLM/Qwen3-ASR/blob/main/finetuning/README.md) | 微调工程可行性 |
| [R10] | [FireRedASR 官方仓库](https://github.com/FireRedTeam/FireRedASR)、[AED-L 模型卡](https://huggingface.co/FireRedTeam/FireRedASR-AED-L)、[LLM-L 模型卡](https://huggingface.co/FireRedTeam/FireRedASR-LLM-L)、[技术论文](https://arxiv.org/abs/2501.14350) | 2025 版本结构、参数、普通话公开 CER、长音频限制 |
| [R11] | [FireRedASR2S 官方仓库](https://github.com/FireRedTeam/FireRedASR2S)、[AED 模型卡](https://huggingface.co/FireRedTeam/FireRedASR2-AED)、[论文](https://arxiv.org/abs/2603.10420) | 2026 版本、四集平均 CER、系统组件与发布日 |
| [R12] | [FireRedASR2-LLM 模型卡](https://huggingface.co/FireRedTeam/FireRedASR2-LLM) | 8B+ 版本、40s 上限、源码与权重 |
| [R13] | [GLM-ASR-Nano-2512 官方模型卡](https://huggingface.co/zai-org/GLM-ASR-Nano-2512)、[官方推理代码入口](https://github.com/zai-org/GLM-ASR) | 1.5B、弱音/复杂声学定位、MIT、Transformers 用法 |
| [R14] | [Kimi-Audio 官方仓库](https://github.com/MoonshotAI/Kimi-Audio)、[Instruct 模型卡](https://huggingface.co/moonshotai/Kimi-Audio-7B-Instruct) | 开放权重、ASR 多任务、微调资源 |
| [R15] | [Belcher & Hatlestad: Helium Speech Formants](https://pubmed.ncbi.nlm.nih.gov/6619420/)、[Duncan: Helium Speech Unscrambling](https://www.isca-archive.org/ecst_1987/duncan87b_ecst.html) | 氦语音共振峰与物理补偿研究背景 |
| [P01] | 项目库：`heliox_vad_alignment_plan.md`（2026-11-04 建立；项目可访问副本） | 二期文件级盘点、VAD/对齐设计、数据禁改及划分规范；**不是直接扫描 WAV 的新结果** |

### 11.1 报告交付范围声明

**已完成**：联网核查与调研、15 个候选、8 个主测方案、项目可访问文档解读、冻结评测集设计、指标公式和统计口径、8 张结果模板、图形说明、工程架构、风险和路线图。  
**未进行**：本地原始数据盘点、人工听写与对齐、权重下载、实际运行、CUDA/显存采集、任何正式 CER 或 RTF 实验；因此所有氦氧实验性能单元均为占位值。

**建议下一步的唯一关键依赖**：先完成 `source_registry` 审计并输出一小批人工确认的 `selection_v1.jsonl`；这一步决定后续所有模型比较是否具有可信度。
