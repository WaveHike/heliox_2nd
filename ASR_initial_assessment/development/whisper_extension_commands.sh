#!/usr/bin/env bash
# Run each benchmark manually after engineering acceptance. Each command runs 391 x 3.
cd /media/xlt/203A28373A280C7A/heliox_2nd/ASR_initial_assessment || exit 1
# Inspect compute processes before starting each command.
nvidia-smi
# Whisper-small
CUDA_VISIBLE_DEVICES=GPU-fea55bb1-feaa-78d1-276c-70aa239f16b7 \
/home/xlt/anaconda3/envs/SEWATER/bin/python -B -m benchmark.runner \
  --model-id whisper_small --model-registry config/model_registry.yaml \
  --config-version fp16_v1 \
  --warmup development/sensevoice/warmup/{01,02,03,04,05}.wav --output-root results
# Whisper-large-v3-turbo, start after Small finishes and GPU is idle.
CUDA_VISIBLE_DEVICES=GPU-fea55bb1-feaa-78d1-276c-70aa239f16b7 \
/home/xlt/anaconda3/envs/SEWATER/bin/python -B -m benchmark.runner \
  --model-id whisper_large_v3_turbo --model-registry config/model_registry.yaml \
  --config-version fp16_v1 \
  --warmup development/sensevoice/warmup/{01,02,03,04,05}.wav --output-root results
# Rebuild the unified comparison after both formal experiments finish.
/home/xlt/anaconda3/envs/SEWATER/bin/python -B -m scripts.summarize_results \
  --select sensevoice_small=fp32_v1 --select whisper_large_v3=fp16_v1 \
  --select paraformer_zh=fp32_v1 --select qwen3_asr_0_6b=bf16_v1 \
  --select qwen3_asr_1_7b=bf16_v1 --select fireredasr2_aed=fp32_v1 \
  --select fun_asr_nano_2512=fp32_v1 --select glm_asr_nano_2512=bf16_v1 \
  --select whisper_small=fp16_v1 --select whisper_large_v3_turbo=fp16_v1 \
  --allow-heterogeneous-software-env
