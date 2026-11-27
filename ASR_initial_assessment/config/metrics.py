import numpy as np
from collections import defaultdict


def calculate_metrics(results, peak_gpu_memory):
    """
    results: 每条音频的识别结果及性能记录
    peak_gpu_memory: 模型进程峰值显存占用，单位 MiB
    """

    if not results:
        raise ValueError("Empty evaluation results")

    depth_stats = defaultdict(
        lambda: {"errors": 0, "ref_chars": 0}
    )

    total_errors = 0
    total_ref_chars = 0
    total_audio_duration = 0.0
    total_inference_time = 0.0

    for item in results:
        errors = (
            item["substitutions"]
            + item["deletions"]
            + item["insertions"]
        )

        ref_chars = item["ref_chars"]
        depth = item["depth"]

        total_errors += errors
        total_ref_chars += ref_chars
        total_audio_duration += item["audio_duration"]
        total_inference_time += item["inference_time"]

        depth_stats[depth]["errors"] += errors
        depth_stats[depth]["ref_chars"] += ref_chars

    if total_ref_chars <= 0 or total_audio_duration <= 0:
        raise ValueError("Invalid evaluation denominator")

    # 各深度 CER
    depth_cer = {}

    for depth, stats in sorted(depth_stats.items()):
        if stats["ref_chars"] <= 0:
            raise ValueError(f"Empty reference at depth {depth}")

        depth_cer[depth] = (
            stats["errors"] / stats["ref_chars"] * 100
        )

    cer_values = np.array(list(depth_cer.values()))

    return {
        # 识别准确性
        "overall_cer": total_errors / total_ref_chars * 100,
        "macro_depth_cer": float(np.mean(cer_values)),
        "worst_depth_cer": float(np.max(cer_values)),
        "std_depth_cer": float(np.std(cer_values, ddof=0)),

        # 推理效率
        "rtf": total_inference_time / total_audio_duration,
        "mean_latency": total_inference_time / len(results),

        # 硬件资源
        "peak_gpu_memory": float(peak_gpu_memory),

        # 辅助分析数据
        "depth_cer": depth_cer,
        "num_utterances": len(results),
        "num_depths": len(depth_cer),
        "total_ref_chars": total_ref_chars,
        "total_audio_duration": total_audio_duration,
        "total_inference_time": total_inference_time
    }
