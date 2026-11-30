# Paraformer-zh 接入记录

## 模型与权重

注册 ID 为 `paraformer_zh`。选择 FunASR 1.3.1 的 ModelScope 别名 `paraformer` 对应的普通中文离线模型 `iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch`。原注册表使用 Hugging Face ID `funasr/paraformer-zh`。在本机 FunASR 的 ModelScope 映射中，`paraformer-zh` 指向 SeACo 变体，`paraformer-zh-streaming` 指向 online 变体。加载固定本地路径可消除短名歧义。模型配置为 Paraformer、50 层 SANM 编码器、CifPredictorV2、ParaformerSANMDecoder，普通话 16 kHz，词表规模 8404。[官方模型卡](https://modelscope.cn/models/iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch)

固定提交为 `6059253cbfda9ea43d6c6f198d38854f09adb298`，权重目录为 `model_assets/Paraformer-large/6059253cbfda9ea43d6c6f198d38854f09adb298/`。按固定提交官方清单逐文件核验了 README、权重、两份配置、词表、分词字典和 CMVN。model.pt 共 880502012 字节，SHA-256 为 `5bba782a5e9196166233b9ab12ba04cadff9ef9212b4ff6153ed9290ff679025`，实际加载 220084533 个参数。运行时每个 worker 验证六个推理文件；哈希保存在注册表。该提交的模型卡标注权重许可证为 Apache License 2.0；工具包发布方说明预训练权重按各自模型卡授权。[固定模型卡](../model_assets/Paraformer-large/6059253cbfda9ea43d6c6f198d38854f09adb298/README.md) · [工具包许可说明](https://github.com/modelscope/FunASR#license)

## 实际运行路径

每个 worker 使用 FunASR 1.3.1 的 AutoModel 加载一次，调用 generate 逐条接收 CPU float32 单声道波形。加载时关闭远程代码并校验参数驻留设备和 dtype。使用模型固有的中文词表；CTC 解码权重与 LM 权重为零，使用 CIF 预测长度及非自回归逐位置 argmax，关闭时间戳。原生 tokenizer 与 sentence_postprocess 在计时范围内；适配器保存接口返回的原始 text 和去首尾空白文本，再交由公共模块归一化。无外部 VAD、标点、热词、LM、额外 ITN 或参考提示。标准环境为 SEWATER、PyTorch 2.4.1、CUDA build 11.8、NVIDIA A40。

FP16 原生路径在第一条样例的 CifPredictorV2.forward → cif_v1 中对空帧张量索引越界。失败记录保存在 Smoke 目录；目前未确定导致 CIF 未产生触发帧的上游数值原因。FP32 模式成功转录同一条中文样例“开放时间早上九点至下午五点”。四条的参数驻留、编码器输入/输出、解码器输入和输出 logits 检查均为 FP32。CIF 内部累加等运算仍遵循 FunASR 的算子类型策略。[FP16 记录](../results/paraformer_zh/smoke/fp16/smoke.json) · [FP32 记录](../results/paraformer_zh/smoke/fp32/smoke.json)

原生路径全句提取 80 维 FBank（25 ms 窗、10 ms 移），7 帧拼接、步幅 6。50.8305 秒开发音频含 813288 个采样点，对应 5081 个 FBank 帧、847 个 LFR 帧。单次编码器调用的输入张量、有效输入长度、有效输出长度均为 847。模型卡推荐普通版输入短于 20 秒，PyTorch 单句推理路径没有配置硬性截断上限；训练数据过滤和导出配置中的长度常量不用于此次推理。已实际验证的最长长度为 50.8305 秒，更长输入的显存界限尚未测量。

## Pilot 复核

三个独立 worker 各成功处理 12 条开发音频，24 次相对 run_01 的标准化文本比对无差异。归一化的参考文本与正式集无完全相同项；开发、预热与正式清单三组之间的 PCM 哈希重叠数为零。此检查涵盖本地输入，公开模型的预训练数据重合情况未知。

原始采样复算的峰值分别为 1254、1254、1252 MiB。三次采样数为 91、87、85，均有效，未观察到无关 GPU 计算进程。目标间隔为 20 ms，三个 run 的实测平均间隔为 114.66、118.73、119.58 ms。因此报告观测峰值，采样间的短时尖峰可能遗漏。Smoke 的归一化及 CUDA 同步计时与 Pilot 沿用同一公共实现；Smoke 的编码器/解码器 hook 仅供长度和 dtype 核对。

## 正式运行

从项目目录执行。Pilot 使用 12 条独立开发音频和 5 条预热，分组键仅代表时长区间。正式输入由统一 runner 锁定为冻结清单。每次加载后、预热前启动 NVML，正式每条音频前后同步 CUDA。单条计时排除磁盘读取、模型加载和预热，包含原生前端、推理、解码与模型专用清理。[Pilot 复算记录](../results/paraformer_zh/pilot/fp32_v1/pilot_verification.json)

```bash
CUDA_VISIBLE_DEVICES=GPU-fea55bb1-feaa-78d1-276c-70aa239f16b7 \
  /home/xlt/anaconda3/envs/SEWATER/bin/python -B -m benchmark.runner \
  --model-id paraformer_zh --model-registry config/model_registry.yaml \
  --config-version fp32_v1 --warmup development/sensevoice/warmup/{01,02,03,04,05}.wav \
  --output-root results
```
