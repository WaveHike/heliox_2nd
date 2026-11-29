"""Create Mandarin TTS engineering fixtures, with known scripts, outside the benchmark."""
import ctypes as c
import hashlib
import json
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1] / "development/sensevoice"
PILOT = [
    "今天晴天。", "请关上窗户。", "我们明天见。", "图书馆已经开门了。",
    "周末我打算去公园散步，然后去附近的小店吃午饭。",
    "天亮以后，值班老师打开教室的门，把黑板上的日期改成了星期五。",
    "从火车站出来，沿着左手边的小路一直向前走，到了第二个路口就可以看到邮局。",
    "午后的校园安静下来。操场旁边有一排树，风吹过时，阳光在地上轻轻晃动。",
    "清晨我们从北门出发，沿着河边的小路向东走。路边的花开了，几个孩子在桥头等着校车。我们停下来看看地图，确认接下来的路线。" * 3 + "最后到达南站。",
    "今天的读书活动在二楼举行。请大家先把书放在桌上，再找一个方便的位置坐下。读完之后可以说说自己最喜欢的地方。" * 3 + "活动在下午结束。",
    "车站大厅的屏幕正在显示发车时间。工作人员提醒大家先核对车票，再带好行李依次排队。过道两旁都留出了足够的空间。" * 3 + "列车最终准时出发。",
    "走进展览馆，首先看到的是城市的老照片。讲解员带着大家从入口走到中庭，沿途介绍街道和建筑的变化。参观结束后我们把笔记整理好。" * 3 + "明天再回到学校。"]
WARMUP = ["早上好。", "请在这里稍等片刻。", "欢迎来到今天的开放活动，请大家依次入场。",
          "这是一次独立的设备检查，我们会先调整座位，然后确认屏幕上的文字是否清楚。" * 2,
          "每天傍晚，管理人员都会检查门窗，把桌椅摆放整齐，并将当天的记录放回柜子里。" * 4]


def main():
    lib = c.CDLL("libespeak-ng.so.1")
    rate = lib.espeak_Initialize(2, 0, None, 0)  # synchronous callback
    if rate <= 0 or lib.espeak_SetVoiceByName(b"cmn") != 0:
        raise RuntimeError("Mandarin espeak-ng voice required")
    chunks = []
    @c.CFUNCTYPE(c.c_int, c.POINTER(c.c_short), c.c_int, c.c_void_p)
    def capture(pointer, count, events):
        if count:
            chunks.append(c.string_at(pointer, count * 2))
        return 0
    lib.espeak_SetSynthCallback(capture)
    rows = []
    for split, texts in (("warmup", WARMUP), ("pilot", PILOT)):
        for i, text in enumerate(texts, 1):
            chunks.clear()
            data = text.encode("utf8") + b"\0"
            if lib.espeak_Synth(data, len(data), 0, 1, 0, 1, None, None):
                raise RuntimeError("speech synthesis failed")
            pcm = np.frombuffer(b"".join(chunks), dtype="<i2").astype("float64")
            pcm = np.clip(np.rint(resample_poly(pcm, 16000, rate)), -32768, 32767).astype("<i2")
            rel = "{}/{:02}.wav".format(split, i)
            path = ROOT / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(path), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", "")); f.writeframes(pcm.tobytes())
            if split == "pilot":
                duration = len(pcm) / 16000
                rows.append(dict(utterance_id="dev-{:02}".format(i), audio_path=rel, reference=text,
                                 audio_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                 audio_duration=duration, sample_rate=16000, over_25s=duration > 25,
                                 sentence_type="synthetic_speech", speaker_id="espeak-ng-cmn",
                                 validation_group=1 if duration < 5 else 2 if duration <= 25 else 3))
    lib.espeak_Terminate()
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    (ROOT / "sensevoice_dev.jsonl").write_bytes(payload)
    (ROOT / "sensevoice_dev.sha256").write_text(hashlib.sha256(payload).hexdigest() + "  sensevoice_dev.jsonl\n")
    print([(r["utterance_id"], r["audio_duration"], r["validation_group"]) for r in rows])


if __name__ == "__main__":
    main()
