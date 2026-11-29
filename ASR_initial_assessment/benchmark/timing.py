"""Wall-clock timing of a complete adapter call on an already loaded waveform."""

import time


def synchronize_device(device):
    """Wait on the local PyTorch device. Remote backends must also wait on their worker."""
    from torch import device as torch_device

    target = torch_device(device)
    if target.type == "cuda":
        import torch
        torch.cuda.synchronize(target)
    elif target.type != "cpu":
        raise ValueError("Unsupported synchronization device: {}".format(target))


def timed_transcribe(adapter, waveform, sample_rate):
    adapter.synchronize()
    start = time.perf_counter()
    try:
        hypothesis = adapter.transcribe(waveform, sample_rate)
    finally:
        adapter.synchronize()
    elapsed = time.perf_counter() - start
    if not isinstance(hypothesis, str):
        raise TypeError("adapter.transcribe must return the complete transcript as a string")
    return hypothesis, elapsed
