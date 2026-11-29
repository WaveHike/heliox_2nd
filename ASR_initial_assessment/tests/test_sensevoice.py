import numpy as np
import pytest

from benchmark.adapters.sensevoice import SenseVoiceAdapter, extract_text


def test_only_model_control_tokens_removed():
    controls = {"<|zh|>", "<|HAPPY|>", "<|Speech|>", "<|withitn|>"}
    raw = "<|zh|><|HAPPY|><|Speech|><|withitn|>不不，压力-3.5 <|literal|>。"
    assert extract_text([{"text": raw}], controls) == (raw, "不不，压力-3.5 <|literal|>。")
    assert extract_text([{"text": ""}], controls) == ("", "")
    assert extract_text([{"text": "<|Speech|>"}], controls) == ("<|Speech|>", "")


@pytest.mark.parametrize("bad", [None, [], [{}], [{"text": None}], [{"text": "一"}, {"text": "二"}]])
def test_invalid_result_is_an_error(bad):
    with pytest.raises((ValueError, TypeError)):
        extract_text(bad, set())


def test_reject_wrong_format_before_inference():
    with pytest.raises(ValueError):
        SenseVoiceAdapter().transcribe(np.ones(16, dtype="float32"), 8000)
