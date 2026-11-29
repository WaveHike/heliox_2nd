# 氦氧语音 ASR 初始模型评估实施方案

> 文件名：`Heliox_ASR_Model_Benchmark_Plan.md`  
> 版本：v2.0（工程实施版） | 2026-11-27  
> 项目：`heliox_2nd/ASR_initial_assessment`  
> 当前状态：第一批清单已冻结，基础框架已通过合成音频和 A40 测量验证。SenseVoiceSmall 已通过 4 条开发音频 Smoke 和 12 条开发音频三次 Pilot，正式清单尚未用于该模型推理。其余七个适配器待接入。
> 本文件是后续 Codex 开发的统一实施规范；七项核心指标、统计口径和输出字段以本版为准。原 v1.0 的模型调研与参考文献仍可单独保留，不在本版重复大篇幅调研。

## 1. 项目目标与范围

第一阶段使用公开的预训练 ASR 权重，在统一的氦氧语音选型集上开展零样本离线识别，比较准确性、跨深度稳定性、推理效率和显存成本，最终保留 2–3 个模型进入后续微调与科研改进。

本阶段只正式报告七项核心指标：

```python
BENCHMARK_METRICS = [
    "overall_cer",
    "macro_depth_cer",
    "worst_depth_cer",
    "std_depth_cer",
    "rtf",
    "mean_latency",
    "peak_gpu_memory",
]
```

替换、删除、插入字数、分深度 CER、样本数、失败状态等仍须保存，但只用于计算、审计和辅助分析，不新增为正式评分指标。暂不将 P95、SER、关键词召回率、功耗、GPU 利用率、CPU 内存、模型加载时间等纳入本阶段主表，也不开展流式、热词、降噪或频谱补偿实验。模型原生必要前端除外。零样本的含义是权重未使用本项目氦氧数据训练或适配，不代表能证明公开模型预训练数据中没有任何氦氧语音。

### 1.1 当前目录与开发约束

用户提供的实际目录：

```text
/media/xlt/203A28373A280C7A/heliox_2nd/ASR_initial_assessment/
├── config/
│   ├── metrics_config.yaml
│   └── metrics.py
└── Heliox_ASR_Model_Benchmark_Plan.md
```

本地目录未挂载至当前报告生成环境，无法读取现有 `metrics_config.yaml` 和 `metrics.py` 的实际内容。以下为接口契约，不宣称现有文件已经满足规范。Codex 必须先读取并检查两个文件，优先复用、最小化修改，禁止不经检查重新实现一套同名或重复的指标模块。保留 `config/` 的现有布局，不强制迁移为 `configs/` 或其他目录。

开发默认规则：原始数据只读；新产物写入本评估目录或明确授权的派生数据目录；先实现和测试评测框架，再逐个接入模型；不得自行大规模下载模型、启动正式评测、修改上游 VAD/对齐结果或开启训练。

## 2. 主测模型与优先顺序

沿用 v1.0 正式调研报告的 8 个主测模型。以下排序是开发接入优先级，不代表氦氧实测排名；模型版本、代码 revision、依赖与许可证在实际部署前再次核验。此前讨论中的 Whisper-turbo 保留为扩展对照，不默认替换原报告中的 GLM-ASR-Nano。

| 顺序 | model_id | 显示名称 | 预训练权重 ID | 选择理由 | 官方代码 |
|---:|---|---|---|---|---|
| 1 | `whisper_large_v3` | Whisper-large-v3 | `openai/whisper-large-v3` | 既有研究对照、生成式基线 | [Whisper](https://github.com/openai/whisper) |
| 2 | `sensevoice_small` | SenseVoiceSmall | `FunAudioLLM/SenseVoiceSmall` | 轻量非自回归对照 | [SenseVoice](https://github.com/QwenAudio/SenseVoice) |
| 3 | `paraformer_zh` | Paraformer-zh | `funasr/paraformer-zh` | 中文非自回归对照 | [FunASR](https://github.com/modelscope/FunASR) |
| 4 | `qwen3_asr_0_6b` | Qwen3-ASR-0.6B | `Qwen/Qwen3-ASR-0.6B` | 新一代较小规模模型 | [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) |
| 5 | `qwen3_asr_1_7b` | Qwen3-ASR-1.7B | `Qwen/Qwen3-ASR-1.7B` | 同系列规模与微调潜力对照 | [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) |
| 6 | `fun_asr_nano_2512` | Fun-ASR-Nano-2512 | `FunAudioLLM/Fun-ASR-Nano-2512` | 中文与复杂语音场景候选 | [Fun-ASR](https://github.com/QwenAudio/Fun-ASR) |
| 7 | `fireredasr2_aed` | FireRedASR2-AED | `FireRedTeam/FireRedASR2-AED` | AED 声学建模候选 | [FireRedASR2S](https://github.com/FireRedTeam/FireRedASR2S) |
| 8 | `glm_asr_nano_2512` | GLM-ASR-Nano-2512 | `zai-org/GLM-ASR-Nano-2512` | 生成式识别与弱语音候选 | [GLM-ASR](https://github.com/zai-org/GLM-ASR) |

扩展模型：`openai/whisper-large-v3-turbo`、`FireRedTeam/FireRedASR2-LLM`、`FunAudioLLM/Fun-ASR-MLT-Nano-2512`。只在主测模型完成且资源允许后单独启用；不因某个模型不适配显存而静默更换 checkpoint。

官方权重页面可通过 `https://huggingface.co/<权重 ID>` 访问；详细公开成绩与许可见原 v1.0 调研。SenseVoice 等权重的具体许可证须独立审核，不能把代码许可等同于权重许可。本版不新增或更新公开数据集分数，不填任何未经实测的氦氧成绩。

## 3. 统一数据输入与数据冻结

### 3.1 已知信息及核验要求

第一批基准评测使用项目根目录下的 `dataset/processed/heliox_data_processed_b1_16k_mono/`。项目负责人已确认本批音文完成人工审核。构建时读取同目录同 stem 的 WAV/TXT，并对照预处理盘点表 `dataset_analysis/heliox_data_processed_b1_normalization_2026-10-27_183519/output_validation.csv` 核验逐文件身份。深度与说话人取自该盘点表确认的相对路径。

### 3.2 主评测集准入条件

- 音频为已经切分的有效目标语音；参考文本是实际听到的内容 `spoken_text`，不是未经复核的朗读脚本 `script_text`。
- 参考文本非空（标准化后仍非空），人工确认对齐；噪声、纯静音、听不清和未复核片段单独登记，不混入主 CER。
- 所有模型使用同一共享的单声道 16 kHz 输入派生版本；原始 96 kHz 数据保留，抗混叠重采样一次，记录工具版本与 hash。若具体模型需要另一输入表示，适配器进行必要的确定性格式转换并记录，不允许额外声学增强。
- 第一批完整保留两条超过 25 秒的片段，以 `over_25s=true` 标记。在模型接入验证中检查最长输入能否完整转录。
- 同一音频 SHA-256、同源录音不同设备副本、相互重叠区间等不得重复计入主榜。按深度数值（米）分组，同一深度的多场次可合并，保留气体比例等元数据。
- 每个深度报告样本数、参考字符数、语音时长；不设未经论证的硬性最小样本阈值。样本不足时标注不稳定，优先补标；不得根据模型分数删深度。深度与氧气比例、日期等可能耦合，分深度结果描述联合工况，不推断单独因果效应。

### 3.3 划分与版本控制

建议划分 `train` / `dev` / `selection` / `final_test`。初始模型对比只使用 `selection`；开发/阈值检查使用 `dev`；最终模型及超参数选定后才解封 `final_test`。源 WAV、同源设备副本、场次与增强来源链不得跨集合；对于重复固定文本，明确是否允许固定脚本跨集合，并另建未见脚本/变化文本评估以防记忆效应。不要随机逐句拆分同一长录音。未知说话人或未知深度验证另行设计，不与主选型表混合。

按实际可用数据决定比例，不预先假定每个深度数据量充分；冻结选型 manifest 后记录 `dataset_version`、`manifest_sha256`、`normalization_version`、深度列表、样本数及排除清单。所有模型必须消费完全相同的 ID 集合。若需要修正标注、音频或深度，生成新版本并重新评测全部模型。

### 3.4 统一输入 manifest

文件：`manifests/heliox1_benchmark_v1.jsonl`。将数据根目录与记录的 `audio_path` 拼接即可定位 WAV。同路径换成 `.txt` 即为参考文本。按 POSIX 相对路径以 Unicode 码点升序写入 UTF-8 JSONL，行尾 LF。`utterance_id` 为去掉扩展名的完整相对路径。

每行包含 `utterance_id`、`audio_path`、`reference`、`depth`（整数米）、`speaker_id`、`sentence_type`（long/short）、`sample_rate`、`audio_duration`（秒）、`over_25s`、`review_status`（human_reviewed）、`audio_sha256`、`text_sha256`、`split`（selection）。两个哈希均覆盖完整文件字节。参考文本用 UTF-8-sig 解码，去掉末尾换行。结果记录中的 `text_type` 取自清单的 `sentence_type`。

`source_clip_path` 是相对于项目根目录的原始切片路径，`source_clip_sha256` 取自预处理盘点表。采集母带 `source_id`、场次 `session_id`、`oxygen_pct` 和 `helium_pct` 无逐条确证时填 null。

从评估目录执行 `/home/xlt/anaconda3/envs/SEWATER/bin/python scripts/build_manifest.py`。全部完整性及盘点验收检查通过后生成 JSONL、统计 JSON 和最后写入的 SHA-256 校验文件。重复执行验证既有文件字节。数据变更需使用新版本。可在 `manifests/` 中执行 `sha256sum -c heliox1_benchmark_v1.sha256` 核验 JSONL；完整核验请重跑构建器。

## 4. 七项指标：唯一统计口径

### 4.1 核心指标一览

| 类别 | 指标 | JSON 字段 | 单位 | 优化方向 |
|---|---|---|---|---|
| 准确性 | Overall CER | `overall_cer` | % | ↓ |
| 准确性 | Macro-depth CER | `macro_depth_cer` | % | ↓ |
| 鲁棒性 | Worst-depth CER | `worst_depth_cer` | % | ↓ |
| 鲁棒性 | Std-depth CER | `std_depth_cer` | pp | ↓ |
| 效率 | RTF | `rtf` | 无量纲 | ↓ |
| 效率 | Mean Latency | `mean_latency` | s | ↓ |
| 资源 | Peak GPU Memory | `peak_gpu_memory` | MiB | ↓ |

内部及 JSON 中 CER 均使用百分数（例如 10% 保存为 `10.0`，不是 `0.1`）；Std-depth CER 使用百分点 pp；秒、MiB 统一，不提前四舍五入。表格显示时才格式化。CER 可能超过 100%（大量插入错误），不得截断。

### 4.2 四项 CER

对每条音频计算字符级 Levenshtein 对齐，得到替换 `S_i`、删除 `D_i`、插入 `I_i`、标准化参考文本长度 `N_i`。每条独立对齐再累加，禁止把所有文本无分隔拼接后跨句匹配。

设深度组集合为 G，共 K 个组，E_i = S_i + D_i + I_i。

```text
CER_depth[g]     = 100 * sum(E_i for i in g) / sum(N_i for i in g)
Overall CER      = 100 * sum(E_i for all i) / sum(N_i for all i)
Macro-depth CER  = mean(CER_depth[g] for g in G)
Worst-depth CER  = max(CER_depth[g] for g in G)
Std-depth CER    = sqrt(mean((CER_depth[g] - Macro-depth CER)^2 for g in G))
                 = np.std(depth_cer_values, ddof=0)
```

- Overall CER：按参考字符数隐式加权，反映全数据整体准确性；不能用逐条 CER 的算术平均替代。
- Macro-depth CER：各深度等权，避免样本多的深度主导总体结论。
- Worst-depth CER：最不利工况的识别错误率，同时记录最差深度（并列全部保存）。
- Std-depth CER：纳入评测的深度之间的总体标准差，越小表示跨工况波动越小；小标准差不代表准确性高，必须结合前三项阅读。这不是 ASR 领域固定标准指标，论文须给出定义。K=1 时数学结果为 0，但不能据此声称跨深度稳定；主榜要求 K≥2。不同数据版本或分组规则下的 Std 不直接比较。

### 4.3 RTF 与 Mean Latency

设共有 M 条音频，L_i 为其实际时长（s），t_i 为该条音频的计时耗时（s）。每个正式 run：

```text
RTF_run          = sum(t_i) / sum(L_i)
Mean_latency_run = sum(t_i) / M
```

若同一模型三次完整正式 run 均成功，主表分别报告三个 run 的 RTF 和 Mean Latency 的算术平均值，并在 summary 中保留每次值与总体标准差（`ddof=0`）。固定样本数与时长时，等价于先对每条三次耗时求均值，再累计。不得平均逐条 RTF 代替整体 RTF，不得以 GPU kernel time 代替完整模型处理的墙钟时间。

RTF<1 表示平均处理速度超过实时播放速度，但本方案是离线切句识别，不能因此声称流式端到端延迟满足潜水通信要求。

**统一计时边界：** 音频已加载到 CPU 后，从模型适配器开始必要的特征提取/输入张量构造/CPU→GPU 转移，到解码、必要的输出整理得到完整转录文本。包括模型原生前端、推理、生成、解码及模型专用文本后处理；不包括文件 I/O、外部重采样、切句/VAD、模型加载、实验 warmup、统一 CER 文本标准化、指标计算、结果写盘。若某后端强制包含内部 I/O 或 VAD，必须记录差异并单列不可完全同口径的结果，不能悄悄混入。

### 4.4 Peak GPU Memory

主指标为本次实验模型进程树在指定 GPU 上的**观测峰值显存**（MiB）。包含权重驻留、CUDA 上下文、缓存和推理中间状态。优先统一使用 NVML (`nvidia-ml-py`) 的 GPU 进程显存统计；字节数除以 2^20 转换为 MiB。监控 worker 及属于它的全部 GPU 子进程，每个采样时刻先按唯一 PID 求和，再取时间轴最大值，不得将不同时间的各 PID 峰值直接相加。

```text
peak_gpu_memory_run = max_t(sum_pid(memory_bytes(pid, t)) / 2^20)
peak_gpu_memory     = max(peak_gpu_memory_run for complete formal runs)
```

从模型加载完成、预热前开始采集，覆盖预热和整个正式推理阶段（包含加载后的权重驻留）；加载阶段瞬时峰值若另测只存诊断数据，不纳入本定义。建议采样间隔 20 ms，保存实际间隔与原始采样日志。NVML 采样可能漏掉极短峰值，报告应注明 observed peak；若 NVML 不支持逐进程显存，不得用 0 代替，也不得静默切换成 PyTorch allocator 指标。该模型标记 `memory_unavailable`，或为全部模型另行建立一致的 GPU 整卡基线扣除协议（独占 GPU），单独列结果。PyTorch 的 `max_memory_allocated`、`max_memory_reserved` 可作诊断，但不混入主表。

## 5. 统一文本标准化与编辑距离

建议 `normalization_version: zh_v1`。参考与预测应用同一函数，原始文本与标准化文本同时保存。基线默认规则：Unicode NFKC → 小写/统一简繁（OpenCC 固定 t2s）→ 删除空白及 Unicode 标点（保留字母、汉字和数字）；不删除有语义的否定词、重复词、语气词、英文或数字。模型专有特殊 token/时间戳等由 adapter 先按文档去除，不可按普通文本盲目正则吞掉内容。

数字默认保留原书写形式，不隐式将所有阿拉伯数字改写成中文数字；涉及读数、深度、压力、时间等语义等价格式，可在冻结前制定并测试对称的数字规则。若本版未实现，`300` 与 `三百` 按字符差异计错，并明确这项局限。不能为了某模型成绩临时更换规则。对小数点、负号等有语义的数字标记，建议在删除标点前做受控保护（或在 `zh_v1` 中约定明确保留），不得造成 `3.5` 与 `35` 等错误等价；规则应在预跑前冻结且测试。

空预测而参考非空：合法识别输出，`status=ok`，全部参考字计删除。推理异常则见 §9，不与合法空预测混淆。标准化后空参考不进入主评测集。

可用 `jiwer` 或既有 `metrics.py` 中的编辑距离实现；固定版本，验证字符级分割，不使用默认词级 WER。若存在多条最优对齐路径，S/D/I 的拆分采用固定实现和 tie-breaking；总编辑距离必须一致。

## 6. 公平评测协议

### 6.1 默认主协议 `offline_v1`

- 同一物理 GPU、独占运行，每次仅一个模型；记录 GPU 型号、UUID、显存容量、驱动、CUDA、Python、PyTorch、框架版本。GPU 实际型号未知，不预设显存容量。
- Batch size=1（每次一条）；不使用跨句上下文、外部热词、外部语言模型、外部词典、任务脚本提示或测试集检索。不允许模型访问 reference。普通话语言标签/中性转录任务指令可用，冻结并记录。模型固有解码器允许使用。
- 尽量统一 FP16；硬件/模型不支持时记录实际精度、量化、后端，不混称为同精度。不要自动降级 CPU 或静默启用量化。FP32/BF16/INT8 等形成明确标注的协议分支，只有资源与精度可比较时才合并主表。
- 采用官方推荐的离线识别解码配置（模型间 beam、解码机制可以不同，完整保存）。关闭可选 VAD、标点模型等外部组件。非必要的辅助任务关闭或只保留 ASR 文本。
- 全部模型用相同冻结清单与确定性顺序；每个模型 3 次独立 worker 完整运行，每次先对 5 条固定的代表性开发集音频预热（覆盖短、中、长），预热样本不计入结果。
- 固定随机种子与确定性解码（如支持，禁用 sampling），`eval()` + inference mode；记录后端非确定性情况。计时用 `time.perf_counter()`，GPU 同步前后包围推理。多进程/vLLM 等须等待实际远端 worker 完成生成，而不是仅同步调度进程的 CUDA context；否则标为计时不可验证。
- 每次完整运行保存输出；准确性主表固定采用首次完整计划运行 `run_01` 的转录计算四项 CER，不平均三次不同预测；比对重复运行的标准化文本一致性，若不同则报告差异并排查，不挑选 CER 最好的运行。失败 run 不可自动替换为最优 run；重试按 §9 处理。

如未来要严格比较同资源约束或加速后端，可新增 `resource_matched_v1`、量化配置等独立协议；先完成默认主协议，不把不同协议的准确性、速度和显存拼接成一行。

### 6.2 配置文件契约

先读取现有 `config/metrics_config.yaml`；如与下列字段命名略异，使用最小兼容调整，不盲目覆盖。建议保留如下最终结构（示意，实际配置以经核验文件为准）：

```yaml
schema_version: "2.0"
metrics:
  accuracy:
    overall_cer: {enabled: true, unit: percent, aggregation: corpus_level, lower_is_better: true}
    macro_depth_cer: {enabled: true, unit: percent, aggregation: mean, group_by: depth, lower_is_better: true}
    worst_depth_cer: {enabled: true, unit: percent, aggregation: max, group_by: depth, lower_is_better: true}
    std_depth_cer: {enabled: true, unit: percentage_point, aggregation: std, group_by: depth, ddof: 0, lower_is_better: true}
  efficiency:
    rtf: {enabled: true, unit: ratio, aggregation: total_inference_time / total_audio_duration, lower_is_better: true}
    mean_latency: {enabled: true, unit: second, aggregation: mean, lower_is_better: true}
  resources:
    peak_gpu_memory: {enabled: true, unit: MiB, measurement: process_gpu_memory, aggregation: max, lower_is_better: true}
benchmark:
  protocol: offline_v1
  batch_size: 1
  warmup_runs: 5
  repeat_runs: 3
  accuracy_run_id: run_01
  synchronize_cuda: true
  include_model_loading_time: false
  include_audio_file_loading_time: false
  include_model_preprocessing_time: true
  include_decoding_time: true
  include_postprocessing_time: true
  include_vad_time: false
  gpu_memory_backend: nvml
  gpu_memory_sample_interval_ms: 20
  normalization_version: zh_v1
  seed: 42
  failure_policy: full_deletion_and_incomplete_run
```

配置中的 `aggregation` 字符串只作枚举/说明，不可 `eval()`；实现使用显式安全分支。批大小、重复次数、精度或归一化规则变化均应导致新的实验配置 hash。

## 7. 结果文件与数据接口（开发必须遵守）

### 7.1 单条音频结果：`utterance_results.jsonl`

每次独立正式 run 下保存一个 `utterance_results.jsonl`，每行一条 JSON；主键为 `(experiment_id, model_id, run_id, utterance_id)`。不在同一个文件中混合不同模型或 run。每条都可审计识别结果和原始耗时。

以下 JSON 为单行记录的展开形式，null 为占位；实际写出时使用 `json.dumps(record, ensure_ascii=False, allow_nan=False)` 一行一个对象。

```json
{
  "schema_version": "2.0",
  "experiment_id": null,
  "model_id": null,
  "run_id": "run_01",
  "utterance_id": null,
  "audio_path": null,
  "audio_sha256": null,
  "source_id": null,
  "session_id": null,
  "depth": null,
  "speaker_id": null,
  "text_type": null,
  "reference": null,
  "hypothesis": null,
  "reference_norm": null,
  "hypothesis_norm": null,
  "substitutions": null,
  "deletions": null,
  "insertions": null,
  "ref_chars": null,
  "audio_duration": null,
  "inference_time": null,
  "status": null,
  "error_type": null,
  "error_message": null,
  "attempt": 1
}
```

| 字段 | 类型/约束 | 说明 |
|---|---|---|
| `experiment_id`, `model_id`, `run_id`, `utterance_id` | string，非空 | 稳定标识；resume 以联合主键判断 |
| `audio_path`, `audio_sha256`, `source_id`, `session_id` | 路径及哈希为 string，来源与场次可为 null | 与冻结 manifest 一致 |
| `depth` | number，m | 规范数值，禁止同一深度混用 `100m` 与 `100` |
| `speaker_id`, `text_type` | string 或 null | 辅助分析元数据，不编造 |
| `reference`, `hypothesis` | string；异常时 hypothesis=null | 真实参考文本与原始模型转录 |
| `reference_norm`, `hypothesis_norm` | string；异常时后者按失败策略为 `""` | 指标输入 |
| `substitutions`, `deletions`, `insertions`, `ref_chars` | 非负 int；`ref_chars>0` | 可直接供现有 `calculate_metrics` 聚合 |
| `audio_duration` | float >0，s | 实际音频时长 |
| `inference_time` | float >=0，s；失败时 null | 当前 run 的真实成功耗时，不是三次平均 |
| `status` | `ok` / `error` / `timeout` / `oom` / `not_run` | 合法空输出为 `ok`；失败不得伪装为成功 |
| `error_type`, `error_message` | string 或 null | 成功为 null，失败记录原因 |
| `attempt` | 正整数 | 独立重试次数；诊断保留原尝试 |

不强制保存逐条 CER 或 RTF（可以派生，避免两份值不一致）。不要按 GPU 进程采样为每条音频伪造峰值显存；显存主指标按完整 run 采集。

### 7.2 单次正式运行结果：`run_summary.json`

每个 run 完成后输出一次；以下 null 与空数组均为结构占位。运行时须填充真实数据。

```json
{
  "schema_version": "2.0",
  "experiment_id": null,
  "model_id": null,
  "run_id": "run_01",
  "status": null,
  "protocol": "offline_v1",
  "manifest_sha256": null,
  "normalization_version": "zh_v1",
  "metrics": {
    "overall_cer": null,
    "macro_depth_cer": null,
    "worst_depth_cer": null,
    "std_depth_cer": null,
    "rtf": null,
    "mean_latency": null,
    "peak_gpu_memory": null
  },
  "depth_cer": {},
  "depth_statistics": [],
  "statistics": {
    "num_expected_utterances": null,
    "num_utterances": null,
    "num_failed_utterances": null,
    "num_depths": null,
    "total_ref_chars": null,
    "total_substitutions": null,
    "total_deletions": null,
    "total_insertions": null,
    "total_audio_duration": null,
    "total_inference_time": null,
    "worst_depths": []
  },
  "memory_measurement": {
    "backend": "nvml_process_tree",
    "unit": "MiB",
    "target_interval_ms": 20,
    "observed_interval_ms": null,
    "num_samples": null,
    "sampling_log": "gpu_memory.jsonl"
  }
}
```

`depth_cer` JSON object 的键统一为深度的规范字符串（如 `"118"`），值为百分数；CSV/计算中深度保持数值排序。`depth_statistics` 数组的每个对象使用下列结构，必须覆盖全部冻结深度：

```json
{"depth":null,"num_utterances":null,"num_failed_utterances":null,"audio_duration":null,"ref_chars":null,"substitutions":null,"deletions":null,"insertions":null,"cer":null}
```

`status` 为 `complete` / `incomplete` / `memory_unavailable` / `not_run`。只要存在失败、未执行样本或计时不可验证，RTF 与 Mean Latency 主指标填 null，不能用成功子集冒充完整评测；四项 CER 按统一失败策略生成诊断性结果。显存采集不完整则主显存为 null。`complete` 表示覆盖全部样本且七项均有效。

### 7.3 单个模型最终结果：`summary.json`

每个模型、每个协议独立输出，保留七个顶层 `metrics` 字段的稳定命名。四项 CER 取预先指定 `run_01`；RTF、Mean Latency 取 3 次完整运行的均值；Peak GPU Memory 取 3 次观测峰值中的最大值。任何一次计划运行不完整，主效率/资源项按严格规则填 null（可保留已完成 run 作为诊断），模型不进入正式 Pareto 排名。禁止跨运行挑选最优 CER、最优速度和最小显存拼成结果。

```json
{
  "schema_version": "2.0",
  "experiment_id": null,
  "model_id": null,
  "model_name": null,
  "model_version": null,
  "checkpoint_id": null,
  "model_revision": null,
  "dataset_version": null,
  "manifest_sha256": null,
  "config_sha256": null,
  "code_commit": null,
  "environment_sha256": null,
  "normalization_version": "zh_v1",
  "protocol": "offline_v1",
  "device": null,
  "gpu_uuid": null,
  "gpu_total_memory_mib": null,
  "precision": null,
  "quantization": null,
  "backend": null,
  "batch_size": 1,
  "status": null,
  "comparable": null,
  "comparability_notes": [],
  "metrics": {
    "overall_cer": null,
    "macro_depth_cer": null,
    "worst_depth_cer": null,
    "std_depth_cer": null,
    "rtf": null,
    "mean_latency": null,
    "peak_gpu_memory": null
  },
  "depth_cer": {},
  "depth_statistics": [],
  "statistics": {
    "accuracy_run_id": "run_01",
    "num_expected_utterances": null,
    "num_utterances": null,
    "num_failed_utterances": null,
    "num_depths": null,
    "total_ref_chars": null,
    "total_substitutions": null,
    "total_deletions": null,
    "total_insertions": null,
    "total_audio_duration": null,
    "total_inference_time": null,
    "worst_depths": []
  },
  "repeat_statistics": {
    "expected_runs": 3,
    "completed_runs": null,
    "run_ids": [],
    "rtf_values": [],
    "rtf_std": null,
    "mean_latency_values": [],
    "mean_latency_std": null,
    "peak_gpu_memory_values": [],
    "peak_gpu_memory_std": null,
    "std_ddof": 0,
    "prediction_mismatch_count": null
  },
  "artifacts": {
    "run_summaries": [],
    "environment": "environment.json",
    "resolved_config": "resolved_config.yaml"
  }
}
```

说明：`statistics` 的字符/样本/时长等统计来自 `run_01`，`total_inference_time` 也是该 run 的成功耗时之和（失败时 null），不是三次耗时总和；模型级 RTF 与 Mean Latency 由 `repeat_statistics` 复算。`prediction_mismatch_count` 定义为其他完整运行中与 run_01 标准化预测不同的 `(run_id, utterance_id)` 对数。`comparable` 必须由协议、硬件、输入覆盖、实际精度及后端计时口径检查给出，不由成绩决定。硬件不足、未跑、无效指标使用 null 和状态，不写 NaN/Infinity/0 伪造实测值。

### 7.4 汇总 CSV 与分深度 CSV

`reports/tables/model_comparison.csv`：每行一个模型及协议，以下为准确列顺序；七项指标连续排列，其他列为审计元数据。

```csv
model_id,model_name,protocol,overall_cer,macro_depth_cer,worst_depth_cer,std_depth_cer,rtf,mean_latency,peak_gpu_memory,precision,backend,device,status,comparable,num_utterances,num_failed_utterances,num_depths,manifest_sha256,experiment_id
```

`reports/tables/depth_comparison.csv`：长表，一行一个模型×深度，便于 pandas groupby、pivot 与绘图。

```csv
model_id,model_name,protocol,depth,cer,num_utterances,num_failed_utterances,ref_chars,audio_duration,substitutions,deletions,insertions,manifest_sha256,experiment_id
```

`reports/tables/run_comparison.csv`：保存每次正式运行结果和状态，便于重复测量复核。

```csv
model_id,protocol,run_id,overall_cer,macro_depth_cer,worst_depth_cer,std_depth_cer,rtf,mean_latency,peak_gpu_memory,status,num_failed_utterances,experiment_id
```

CSV 使用 UTF-8，空字段表示 null；不得直接手工编辑表格后作为实验来源。所有 CSV/Markdown/图由 JSONL 与 JSON 自动生成。

## 8. 论文表格与可视化

### 8.1 论文主表（唯一七指标格式）

文件：`reports/tables/paper_main_table.md`；所有模型使用同一个冻结 manifest、协议、硬件和可比较的推理精度。未测均显示 `—`。只列主测 8 个模型；可在表末增添经过同协议测试的扩展模型。

| Model | Overall CER (%) ↓ | Macro-depth CER (%) ↓ | Worst-depth CER (%) ↓ | Std-depth CER (pp) ↓ | RTF ↓ | Mean Latency (s) ↓ | Peak GPU Memory (MiB) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Whisper-large-v3 | — | — | — | — | — | — | — |
| SenseVoiceSmall | — | — | — | — | — | — | — |
| Paraformer-zh | — | — | — | — | — | — | — |
| Qwen3-ASR-0.6B | — | — | — | — | — | — | — |
| Qwen3-ASR-1.7B | — | — | — | — | — | — | — |
| Fun-ASR-Nano-2512 | — | — | — | — | — | — | — |
| FireRedASR2-AED | — | — | — | — | — | — | — |
| GLM-ASR-Nano-2512 | — | — | — | — | — | — | — |

显示规则：CER 和 Std-depth 保留 2 位小数；RTF 与 Mean Latency 保留 3 位小数；峰值显存保留 1 位小数或整数（全文统一）。论文如需使用 GiB，只在输出层统一除以 1024，源 JSON 永远保存 MiB；表头同步改为 GiB。比较使用未舍入原始值，必要时对显示精度导致的并列予以说明。全部七项均为越低越好，只有 `complete` 且 `comparable=true` 的记录参与最佳值加粗；并列按事先固定容差处理。不完整模型可在单独状态表报告，不标为优胜者。

表注建议：

> All models are evaluated on the same frozen heliox selection set with a batch size of one. Overall CER is computed at the corpus level. Macro-depth CER, worst-depth CER, and Std-depth CER are the mean, maximum, and population standard deviation of depth-wise corpus CERs, respectively. RTF and mean latency are averaged over three independent runs, whereas peak GPU memory is the maximum observed process-tree GPU memory across those runs. Lower values are better for all metrics.

该表注只在实际完成三次完整运行、统一协议成立后使用；若修改协议，随结果同步更新。Std-depth CER 是跨深度标准差，不是三次运行之间的标准差；两者严禁混淆。

### 8.2 分深度 CER 表

由 `depth_comparison.csv` 自动 pivot，按实际深度数值升序生成列（下表仅为排版模板；0 m、118 m、300 m 是否属于最终选型集，以实际冻结 manifest 为准）。深度过多时，论文正文展示深度区间图，完整精确深度表放附录或补充材料；核心四指标仍基于同一原始冻结分组。

| Model | Depth 1 CER (%) | Depth 2 CER (%) | … | Depth K CER (%) | Macro-depth CER (%) | Worst-depth CER (%) | Std-depth CER (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Whisper-large-v3 | — | — | — | — | — | — | — |
| SenseVoiceSmall | — | — | — | — | — | — | — |
| Paraformer-zh | — | — | — | — | — | — | — |
| Qwen3-ASR-0.6B | — | — | — | — | — | — | — |
| Qwen3-ASR-1.7B | — | — | — | — | — | — | — |
| Fun-ASR-Nano-2512 | — | — | — | — | — | — | — |
| FireRedASR2-AED | — | — | — | — | — | — | — |
| GLM-ASR-Nano-2512 | — | — | — | — | — | — | — |

同时自动输出 `dataset_depth_statistics.csv`：`depth,num_utterances,ref_chars,audio_duration,num_sessions,num_speakers`。未知说话人另行统计，不计为一个真实说话人。深度列标题应包含单位 m；主表的 Std-depth CER 不能从已经四舍五入的深度值反算。

### 8.3 重复测量附表

| Model | RTF run 1 | RTF run 2 | RTF run 3 | RTF mean ± std | Latency mean ± std (s) | Peak memory max (MiB) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| Model A | — | — | — | — | — | — | Not run |

附表不增加核心评分指标，仅展示重复测量的可复现性。此处 std 为 run 间的波动，不是 Std-depth CER。

### 8.4 绘图输出

| 图名（建议保存 PNG + PDF） | 数据源 | 内容与用途 |
|---|---|---|
| `overall_cer_bar` | model_comparison.csv | 8 个模型 Overall CER 横向对比 |
| `depth_robustness_bar` | 同上 | Macro-depth / Worst-depth CER 分组柱；Std-depth CER 单独子图或独立图，防止尺度误读 |
| `cer_by_depth` | depth_comparison.csv | x=实际深度（m，按真实间隔），y=CER（%），每模型一条曲线；不把缺失工况插值成实测 |
| `depth_cer_heatmap` | 同上 | 行=模型，列=深度，统一色标，未测值留空 |
| `cer_vs_rtf` | model_comparison.csv | x=RTF，y=Overall CER，突出 Pareto 点 |
| `cer_vs_memory` | 同上 | x=Peak GPU Memory（MiB），y=Overall CER |
| `rtf_latency_comparison` | run_comparison.csv | 两个独立单位的图，展示均值与重复标准差 |

如需置信区间，应按场次或同源录音分组 bootstrap，而非把同一长录音的所有切片视作独立样本；作为辅助分析，不扩展主表七项。可视化脚本不得合成示例成绩作为正式实验结果。

## 9. 失败处理与实验完整性

### 9.1 失败样本处理规则

| 情况 | status | 准确性处理 | 效率与资源处理 |
|---|---|---|---|
| 正常输出（含合法空文本） | ok | 正常编辑距离；空输出全部计删除 | 正常计时 |
| 解码异常 | error | 诊断性 CER 按整句删除 | 主效率指标无效 |
| 超时 | timeout | 同上 | 记录实际超时诊断信息，主效率指标无效 |
| GPU OOM | oom | 同上 | 记录显存与错误，不视为可部署 |
| 未执行/worker 崩溃后剩余样本 | not_run | 尚无正式完整 CER；若生成保守诊断 CER，则对已知参考的未执行样本计全删除并明确标注 | 主效率指标无效 |
| 输入损坏、参考缺失等数据错误 | 数据审计失败 | 暂停该版本的全部模型评测，修正后统一冻结新清单 | 不允许单模型静默删除 |

异常行的 `hypothesis=null`、`hypothesis_norm=""`、S=I=0、D=N（当参考可用）；`inference_time=null`。不得把异常行当作真正空输出或把失败耗时记为 0。四项 CER 若含失败惩罚只能作为带状态的诊断结果，不能用作正式排名。缺少任一冻结样本、重复 ID 或元数据不一致时，汇总程序必须拒绝输出 `complete`。

### 9.2 断点续跑与日志

准确性记录可按 `(experiment_id, model_id, run_id, utterance_id)` 恢复，原始尝试保留日志；同一正式 run 不允许跨不同 worker/不同冷启动拼接效率数据和显存峰值。中断的效率 run 应从头重跑，重新预热并完整采样；旧 run 标记失败，保留原始记录，通过 attempt 目录管理重试，不覆盖。只允许因明确的技术错误执行事先规定的重试（建议最多一次），不因 CER 不理想重跑。正式采用首次满足完整性且配置一致的重试结果，记录被替代的尝试；若无法完成则保留不完整状态。

- 写入 UTF-8 JSONL、每条 flush；对可能的断尾半行做校验并保留损坏记录，禁止不经审计静默删除。
- `summary.json` 先写临时文件，验证后原子 rename；完成全部检查才生成 `_SUCCESS`。中断或不完整运行没有该标记。
- experiment_id 由 manifest hash、model revision、protocol/config hash、normalization version、code commit（若未纳入 Git 则源文件 hash）、environment hash 等稳定字段计算，避免错用旧结果。
- 记录日志：启动参数、GPU/进程信息、依赖、错误、重复预测差异、采样中断、实际运行顺序。

## 10. 工程目录与模块设计

现有三个文件保持位置，其他按开发需要逐步创建，不提前生成大量空目录。推荐结构：

```text
ASR_initial_assessment/
├── Heliox_ASR_Model_Benchmark_Plan.md
├── config/
│   ├── metrics_config.yaml       # 已有：七指标及测量配置
│   ├── metrics.py                # 已有：唯一核心指标实现
│   ├── __init__.py               # 如需要 package import
│   ├── model_registry.yaml       # 新：模型 ID、权重、环境、adapter、解码参数
│   └── dataset_config.yaml       # 新：只读数据根路径、manifest 与派生路径
├── manifests/
│   ├── source_audit.jsonl
│   ├── heliox1_benchmark_v1.jsonl
│   ├── heliox1_benchmark_v1.sha256
│   ├── heliox1_benchmark_v1_statistics.json
│   ├── exclusions.jsonl
│   └── split_audit.json
├── benchmark/
│   ├── __init__.py
│   ├── dataset.py                # 数据加载、校验及统一音频输入
│   ├── normalization.py          # 统一文本标准化
│   ├── timing.py                 # perf_counter + worker 同步
│   ├── gpu_monitor.py            # NVML 进程树显存采样
│   ├── worker.py                 # 单模型运行逻辑
│   ├── runner.py                 # 外层调度、环境隔离、重试
│   ├── result_io.py              # schema/JSONL/JSON/hash
│   └── adapters/
│       ├── base.py
│       ├── whisper.py
│       ├── sensevoice.py
│       ├── paraformer.py
│       ├── qwen3_asr.py
│       ├── fun_asr_nano.py
│       ├── fireredasr2.py
│       └── glm_asr.py
├── scripts/
│   ├── audit_dataset.py
│   ├── build_manifest.py
│   ├── check_leakage.py
│   ├── smoke_test.py
│   ├── run_benchmark.py
│   ├── summarize_results.py
│   └── plot_results.py
├── environments/                 # 各环境依赖锁定文件，不存环境本体
├── tests/                        # 单元测试与假模型集成测试
├── results/
│   └── <experiment_id>/
│       └── <model_id>/
│           ├── environment.json
│           ├── resolved_config.yaml
│           ├── run_01/
│           │   ├── utterance_results.jsonl
│           │   ├── gpu_memory.jsonl
│           │   ├── run_summary.json
│           │   ├── worker.log
│           │   └── _SUCCESS
│           ├── run_02/           # 同 run_01
│           ├── run_03/           # 同 run_01
│           └── summary.json
└── reports/
    ├── tables/
    │   ├── model_comparison.csv
    │   ├── depth_comparison.csv
    │   ├── dataset_depth_statistics.csv
    │   ├── run_comparison.csv
    │   ├── paper_main_table.md
    │   └── paper_depth_table.md
    └── figures/
```

`results/<experiment_id>/<model_id>/` 中 experiment_id 可包含模型 revision，因此不同模型的 experiment_id 可能不同；汇总时按共同 dataset hash + protocol + 硬件与可比较配置筛选，而不是要求各模型 experiment_id 相同。多批实验报告放独立输出目录，避免覆盖旧表。

### 10.1 统一 ASR 接口

所有模型通过 adapter 实现，模型专属的依赖与解码逻辑只存在于 adapter 内。Qwen3-ASR 两个尺寸共用适配器，通过配置切换。下列为接口契约示意，不是已经部署的推理代码。

```python
from typing import Protocol
import numpy as np

class ASRAdapter(Protocol):
    def load(self, model_config: dict) -> None: ...
    def transcribe(self, waveform: np.ndarray, sample_rate: int) -> str: ...
    def synchronize(self) -> None: ...
    def close(self) -> None: ...
```

- 输入：共享 CPU waveform，单声道 float32，16 kHz（经过数据集冻结的统一处理）；必要的原生格式转换由 adapter 执行并计时。
- 输出：原始 ASR 转录字符串；特殊任务标记由 adapter 移除，不调用统一 CER 计算，不访问 reference 或深度元数据作为模型条件（本阶段零样本无条件）。
- `synchronize()`：等待实际模型所在 GPU/后端的工作完成；异步后端必须验证等待完成的边界。无法验证则不声称同口径延迟。
- 每个 worker 只加载一个模型，避免显存残留和依赖互相污染；Python/Conda 环境可以按兼容后端共享，但必须各自锁定依赖。主控进程不 import 全部模型包。

### 10.2 模型配置示意

`config/model_registry.yaml` 的单模型示例（路径、commit、实际精度待部署确认）：

```yaml
models:
  whisper_large_v3:
    model_name: Whisper-large-v3
    checkpoint_id: openai/whisper-large-v3
    revision: null
    local_model_path: null
    adapter: benchmark.adapters.whisper:WhisperAdapter
    python_executable: null
    backend: null
    requested_precision: fp16
    device: cuda:0
    language: zh
    task: transcribe
    decoding: {}
    enabled: true
```

所有主测模型均必须注册。`revision`、环境可执行文件、权重路径与明确解码参数在正式运行前填充并校验；不使用猜测值。下载和安装应依照 §2 中对应官方仓库说明，按实际 GPU/driver 兼容性确定 torch/CUDA/依赖版本，不强行用一个环境安装全部模型。正式运行应使用本地已验证权重，禁止默认联网自动下载大型权重；涉及 `trust_remote_code` 先审阅并固定 revision。

### 10.3 现有 `config/metrics.py` 的复用要求

保留上一轮约定的核心调用方式：

```python
calculate_metrics(results, peak_gpu_memory)
```

- `results` 是一个正式 run 的完整逐条记录；其 `substitutions/deletions/insertions/ref_chars/depth/audio_duration/inference_time` 与 §7.1 一致。
- 对完整 run，返回七指标及 `depth_cer`、样本统计；实现参考 §4。`peak_gpu_memory` 由监控模块提供，指标模块不负责启动 GPU 监控。
- 如果当前函数仅支持全部成功记录，保留其核心算术实现并在汇总层校验完整性；失败诊断性 CER 通过拆出的准确性子函数或兼容路径处理，不给原函数传伪造耗时。若现有函数不能支持 null 或缺失运行，进行最小必要扩展并增加回归测试。
- 模型级重复聚合由 `summarize_results.py` 调用同一核心实现，再按 §7.3 聚合，不在每个 adapter 内复制计算逻辑。禁止两套 CER 算法或多个不一致的字段命名。

统一计时骨架（适配器输入已在 CPU，监控在另一个采样线程/进程运行）：

```python
import time

adapter.synchronize()
t0 = time.perf_counter()
hypothesis = adapter.transcribe(waveform, sample_rate)
adapter.synchronize()
inference_time = time.perf_counter() - t0
# 此后进行统一文本标准化、编辑距离计算和 JSONL 写盘
```

监控器需记录 `monotonic_ns`、GPU UUID、PID 列表、各 PID bytes、总 bytes 与采样有效状态；采样不可阻塞主推理线程，不得重复统计子进程 PID。结束时确保采样线程关闭、日志落盘。

## 11. 测试用例与验收

以下数字全部是人工构造的单元测试 fixture，不是实际氦氧语音结果。

### 11.1 指标计算最小样例

```python
fixture = [
    {"depth": 0, "substitutions": 1, "deletions": 0, "insertions": 0,
     "ref_chars": 10, "audio_duration": 2.0, "inference_time": 0.5},
    {"depth": 0, "substitutions": 0, "deletions": 0, "insertions": 0,
     "ref_chars": 90, "audio_duration": 8.0, "inference_time": 1.0},
    {"depth": 300, "substitutions": 3, "deletions": 1, "insertions": 0,
     "ref_chars": 20, "audio_duration": 4.0, "inference_time": 0.6},
]
fixture_peak_gpu_memory = 1024.0
```

期望：深度 0 CER = 1%，深度 300 CER = 20%；Overall CER = 5/120×100 = 4.1666666667%，Macro-depth CER = 10.5%，Worst-depth CER = 20%，Std-depth CER = 9.5 pp，RTF = 2.1/14 = 0.15，Mean Latency = 2.1/3 = 0.7 s，Peak GPU Memory = 1024 MiB。该 fixture 刻意设置不同参考字数和音频时长，用于抓住误用逐句平均 CER/RTF 的 bug。

### 11.2 必须覆盖的测试

| 测试 | 验收条件 |
|---|---|
| CER 完全正确、单替换、单删除、单插入 | 字符级编辑距离正确；S/D/I 非负整数 |
| 合法空预测 | D=N，status=ok，CER=100% |
| 插入过多 | CER 允许大于 100% |
| 简繁/空格/标点/全角转换 | 参考和预测对称，实际数字语义不被错误删除 |
| 不等深度样本量与字数 | Overall CER 不等同 Macro-depth CER；通过上方 fixture |
| 总体标准差 | `ddof=0`；仅一个深度时不能进入跨深度主榜 |
| RTF 加权 | 必须按总时间/总时长，不按逐条 RTF 算术平均 |
| 空结果、空参考、零时长、未知深度 | 抛出可理解错误或由数据审计拒绝 |
| 推理失败 | 状态、完整性标记、诊断删除惩罚正确，效率不填 0 |
| 重复运行汇总 | CER 固定 run_01，RTF/Latency 取均值，GPU memory 取最大值 |
| NVML 采样缺失与多 PID | 缺失不记零；同一时刻进程树求和，跨时间取最大 |
| 重复/缺失/额外 ID | 不能输出 complete 或 _SUCCESS |
| JSON 与 CSV schema | 字段、单位、null 及列顺序严格匹配 §7 |
| 同源跨 split、重复音频 | 启动前拒绝不合法的 manifest |
| 断点续跑 | 不重复记录成功 ID；不把跨 worker 拼接当正式效率 run |
| 假模型端到端流程 | 无 GPU/无权重时可测试 adapter → 指标 → JSON → CSV → 表格生成 |

## 12. 实际执行顺序（Codex 开发任务）

建议每一步完成后运行单元测试、检查 diff 和生成物，再继续下一步；不在本阶段同时实现全部模型。

| 阶段 | 实施任务 | 验收交付 |
|---|---|---|
| P0 | 只读审计当前目录、现有 YAML/Python、数据路径、当前 GPU | 文件与字段差异清单、数据/硬件报告，明确未知项 |
| P1 | 完成统一 schema、文本标准化、编辑距离和现有指标回归测试 | `metrics.py` 复用或最小调整，fixture 全通过 |
| P2 | 审计音频及参考文本，准备可信 manifest；必要时人工对齐与泄漏检查 | 冻结 manifest、排除清单、数据统计及 hash |
| P3 | 实现 adapter 协议、计时、NVML、日志和汇总层，使用假模型测试 | JSONL/JSON/CSV/Markdown 全链路通过，不下载权重 |
| P4 | 经用户允许后，选择 Whisper-large-v3 或已有本地权重做小规模 smoke test | 5–10 条开发集样本记录，确认时长/前端/同步/显存口径 |
| P5 | 逐个接入其余主测模型，按独立环境验证 | 每模型环境锁、模型 revision、推理适配器、smoke log |
| P6 | 获准后在同一冻结选型集上正式执行三次重复 | 8 模型 summary、完整状态与重复日志 |
| P7 | 自动生成论文表与图、完成 Pareto 与研究潜力分析 | 选型报告，保留 2–3 个模型；最终测试仍未使用 |

现有入口包括清单构建、pytest 和 `python -m benchmark.runner`。实际 GPU 测试须将环境变量 `BENCHMARK_TEST_GPU_UUID` 和 `CUDA_VISIBLE_DEVICES` 设为目标 GPU 的完整 UUID。下列 audit、leakage、smoke 及论文导出脚本仍为拟开发命令。

```bash
cd /media/xlt/203A28373A280C7A/heliox_2nd/ASR_initial_assessment

# P0–P3：不下载权重，不正式跑 ASR
python scripts/audit_dataset.py --config config/dataset_config.yaml --read-only
/home/xlt/anaconda3/envs/SEWATER/bin/python scripts/build_manifest.py
python scripts/check_leakage.py --manifest manifests/heliox1_benchmark_v1.jsonl
python -m pytest tests/ -q

# P4：仅在用户允许且权重已存在后运行
python scripts/smoke_test.py --model-id whisper_large_v3 --max-samples 10

# P6：仅在用户批准正式评测后运行
python -m benchmark.runner --model-id sensevoice_small \
  --warmup development/sensevoice/warmup/{01,02,03,04,05}.wav

# 所有模型完成后汇总
python scripts/summarize_results.py --results results --output reports/tables
python scripts/plot_results.py --tables reports/tables --output reports/figures
```

禁止 `--resume` 使用不同 manifest 或不同配置的历史结果。`build_manifest.py` 只创建新清单，不能自动宣称未经审核的转录已人工确认。

## 13. 基础模型选型与后续研究

先过滤无法完整运行、显存超预算或计时协议不可比较的模型。由于部署目标硬件和延迟预算尚未指定，不预设具体阈值；正式选型前根据实际设备设定并记录。核心七指标不直接等权相加：Overall/Macro/Worst/Std 彼此相关，且 RTF 与 Mean Latency 在同一音频集合上仅相差固定因子（平均音频时长），重复加权会人为放大同一信息。

建议以 Overall CER、Worst-depth CER、RTF、Peak GPU Memory 为 Pareto 的主要目标，Macro-depth 和 Std-depth 作为跨工况解释与近似并列时的辅助决策；Mean Latency 用于展示实际秒级处理耗时。Pareto 支配关系：模型 A 在全部所选目标不差于 B、至少一个严格优于 B，则 A 支配 B。使用未舍入的数值；也可先报告三目标 Overall CER/RTF/Memory 的二维投影，明确区别。

最终保留：准确性优先候选、效率/资源折中候选、具有声学适配与训练开放性的科研候选（可重叠，最终总数 2–3 个）。模型架构开放性、官方训练支持、LoRA/Adapter 可接入性、许可证与改进成本采用独立定性表，不伪造统一量化分数。零样本表现最好并不自动等于微调后最优。

| Model | 识别优势（待测） | 跨深度表现（待测） | 资源可行性（待测） | 微调/结构改进可行性（待核验） | 保留理由 |
|---|---|---|---|---|---|
| 候选模型 | — | — | — | — | — |

第二阶段可在保留模型中开展 LoRA/Adapter、编码器频谱补偿、深度或气体比例条件引导、多深度联合训练与未知工况泛化。使用 train 训练、dev 调参，冻结方法后在 final_test 对比未适配模型与改进模型，仍报告同一七项指标。第一阶段是离线 ASR 模型筛选，不可用此七项结果直接宣称潜水应急通信安全达标；完整 VAD、关键词漏报、指令错误率和真实通信延迟需在后续部署评估中另行验证。

## 14. 当前交付与 Codex 启动要求

本版为 Markdown 计划，不包含正式推理结果，也未修改本地 `metrics_config.yaml`、`metrics.py`、原始数据、模型文件或其他项目代码。原 v1.0 调研与模型来源建议另存为 `Heliox_ASR_Model_Research_v1.md`（可选备份名），新版同名文件作为工程实施主计划。

可直接将以下任务发给 Codex：

> 请阅读 `Heliox_ASR_Model_Benchmark_Plan.md`、`config/metrics_config.yaml` 和 `config/metrics.py`，检查实际目录与计划的差异。以 Plan v2.0 定义的七项核心指标及 JSONL/JSON/CSV schema 为唯一统计契约，优先复用现有配置与指标代码。先只执行 P0–P1：只读检查项目结构、数据目录、配置及指标实现，建立最小回归测试与上述人工 fixture，输出问题清单、修改 diff（如需修改仅限评测代码及测试）、测试结果和下一步 P2–P3 的实施计划。不要删除或覆盖原始数据，不要修改现有 VAD/对齐产物，不要下载大型权重，不要正式运行 ASR，不要开展训练。发现真实数据缺少参考文本或逐句对齐时，只报告缺口，不编造标签。待确认 P0–P1 后再进入后续阶段。

### 参考与依据

- 原项目报告 `Heliox_ASR_Model_Benchmark_Plan.md` v1.0，调研日期 2026-11-27；包含 15 个候选模型、官方公开成绩、许可证与来源清单；本版继承其 8 个主测模型而非重新进行最新模型检索。
- 项目已有 `heliox_vad_alignment_plan.md`，建立于 2026-11-04：原始数据盘点、人工 VAD/文本对齐及数据保护规则。历史盘点不能代替当前磁盘扫描。
- 模型官方代码与权重 ID：见 §2。执行时固定版本并复核实际后端要求。
- GPU 过程指标参考 [NVIDIA NVML API](https://docs.nvidia.com/deploy/nvml-api/)、[PyTorch CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html)；本方案采用观测进程峰值而非 PyTorch allocator 峰值。

所有预热次数、重复次数、采样间隔、精度优先级、归一化与片段长度建议为工程默认值，不是用户已经实测或潜水行业的强制标准；变更应在正式选型前冻结，并由所有可比较模型共同遵守。
