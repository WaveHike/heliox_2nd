# Whisper-large-v3 工程验收

注册项 `whisper_large_v3` 使用 SEWATER 中的 openai-whisper 20250625、PyTorch 2.4.1、CUDA build 11.8，在 NVIDIA A40 上运行。权重取自已安装 Whisper 包的 large-v3 发布地址，文件名为 `model_assets/Whisper-large-v3/large-v3.pt`，共 3,087,371,615 字节，实际参数数目 1,541,570,560。每次加载先核对官方 SHA-256 `e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb`。原版权重与代码使用 MIT 许可证。[OpenAI 许可证说明](https://github.com/openai/whisper#license)

中文单条整段转录使用单温度 0 的贪心解码，提高重复性；无 beam、温度回退或初始提示。原生默认阈值为 no_speech=0.6、compression_ratio=2.4、logprob=-1.0。condition_on_previous_text 允许同一音频的后续窗口使用其先前窗口的文本，每条音频单独调用 transcribe。权重以 FP32 驻留；Smoke 编码器输入和输出均实测为 FP16。50.8305 秒开发音频通过两个 3000 帧的原生 Mel 窗口，第二个从 28.70 秒开始，最后输出片段时间戳为 50.80 秒。包括末尾窗口的前端、解码和清理全程计时。

[Smoke 报告](../results/whisper_large_v3/smoke/fp16/smoke.json) 含四条输入的原始、去首尾空白及归一化文本，带窗口、耗时和释放记录。Smoke 使用编码器 hook 观察窗口；Pilot 使用常规适配器。Pilot 的 5 条独立预热和 12 条合成音频复用 SenseVoice 开发集。每次先加载，开始 NVML 进程树采样，完成预热，逐条同步计时，结束采样，最后释放模型。只对 12 条逐条记录计分和汇总时间。三个时长组分别为 <5 秒、5–25 秒和 >25 秒。复算与数据交叉核验保存于 [Pilot 验证文件](../results/whisper_large_v3/pilot/fp16_v1/pilot_verification.json)。

以下命令在项目目录运行。历史 Smoke 与 Pilot 有写入保护；复验应给新输出根目录或新配置版本。正式评测由实验负责人手动执行。

```bash
export CUDA_VISIBLE_DEVICES=GPU-fea55bb1-feaa-78d1-276c-70aa239f16b7
PYTHON=/home/xlt/anaconda3/envs/SEWATER/bin/python
"$PYTHON" -B -m benchmark.runner --model-id whisper_large_v3 \
  --model-registry config/model_registry.yaml --config-version fp16_v1 \
  --warmup development/sensevoice/warmup/{01,02,03,04,05}.wav --output-root results
"$PYTHON" -B -m scripts.summarize_results --select sensevoice_small=fp32_v1 \
  --select whisper_large_v3=fp16_v1
```

以上汇总命令用于 Whisper 正式实验完成后。当前汇总命令只需 `--select sensevoice_small=fp32_v1`。正式结果与开发结果使用不同入口目录与协议。
