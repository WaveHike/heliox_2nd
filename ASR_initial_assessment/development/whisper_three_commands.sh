# Manually run each formal command after engineering acceptance.
cd /media/xlt/203A28373A280C7A/heliox_2nd/ASR_initial_assessment || exit 1

# Whisper-medium
nvidia-smi
CUDA_VISIBLE_DEVICES=GPU-fea55bb1-feaa-78d1-276c-70aa239f16b7 \
/home/xlt/anaconda3/envs/SEWATER/bin/python -B -m benchmark.runner \
  --model-id whisper_medium --model-registry config/model_registry.yaml \
  --config-version fp16_v1 --warmup development/sensevoice/warmup/{01,02,03,04,05}.wav \
  --output-root results

# Whisper-base
nvidia-smi
CUDA_VISIBLE_DEVICES=GPU-fea55bb1-feaa-78d1-276c-70aa239f16b7 \
/home/xlt/anaconda3/envs/SEWATER/bin/python -B -m benchmark.runner \
  --model-id whisper_base --model-registry config/model_registry.yaml \
  --config-version fp16_v1 --warmup development/sensevoice/warmup/{01,02,03,04,05}.wav \
  --output-root results

# Whisper-tiny
nvidia-smi
CUDA_VISIBLE_DEVICES=GPU-fea55bb1-feaa-78d1-276c-70aa239f16b7 \
/home/xlt/anaconda3/envs/SEWATER/bin/python -B -m benchmark.runner \
  --model-id whisper_tiny --model-registry config/model_registry.yaml \
  --config-version fp16_v1 --warmup development/sensevoice/warmup/{01,02,03,04,05}.wav \
  --output-root results

# After all three formal experiments finish, rebuild the 16-model comparison.
/home/xlt/anaconda3/envs/SEWATER/bin/python -B -m scripts.summarize_results \
  --select whisper_large_v3=fp16_v1 \
  --select sensevoice_small=fp32_v1 \
  --select paraformer_zh=fp32_v1 \
  --select qwen3_asr_0_6b=bf16_v1 \
  --select qwen3_asr_1_7b=bf16_v1 \
  --select fun_asr_nano_2512=fp32_v1 \
  --select fireredasr2_aed=fp32_v1 \
  --select glm_asr_nano_2512=bf16_v1 \
  --select whisper_small=fp16_v1 \
  --select whisper_large_v3_turbo=fp16_v1 \
  --select paraformer_aishell2=fp32_v1 \
  --select wenet_conformer=fp32_v1 \
  --select zipformer_transducer=fp32_v1 \
  --select whisper_medium=fp16_v1 \
  --select whisper_base=fp16_v1 \
  --select whisper_tiny=fp16_v1 \
  --allow-heterogeneous-software-env
