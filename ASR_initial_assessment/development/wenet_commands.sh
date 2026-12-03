# Run manually after engineering acceptance, with no other GPU compute process.
cd /media/xlt/203A28373A280C7A/heliox_2nd/ASR_initial_assessment || exit 1
nvidia-smi
CUDA_VISIBLE_DEVICES=GPU-fea55bb1-feaa-78d1-276c-70aa239f16b7 \
/media/xlt/203A28373A280C7A/heliox_2nd/ASR_initial_assessment/environments/WeNet/bin/python -B -m benchmark.runner \
  --model-id wenet_conformer --model-registry config/model_registry.yaml \
  --config-version fp32_v1 --warmup development/sensevoice/warmup/{01,02,03,04,05}.wav \
  --output-root results
# Rebuild the unified comparison after formal completion.
/home/xlt/anaconda3/envs/SEWATER/bin/python -B -m scripts.summarize_results \
  --select sensevoice_small=fp32_v1 --select whisper_large_v3=fp16_v1 \
  --select paraformer_zh=fp32_v1 --select qwen3_asr_0_6b=bf16_v1 \
  --select qwen3_asr_1_7b=bf16_v1 --select fireredasr2_aed=fp32_v1 \
  --select fun_asr_nano_2512=fp32_v1 --select glm_asr_nano_2512=bf16_v1 \
  --select whisper_small=fp16_v1 --select whisper_large_v3_turbo=fp16_v1 \
  --select paraformer_aishell2=fp32_v1 --select wenet_conformer=fp32_v1 \
  --allow-heterogeneous-software-env
