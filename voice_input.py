"""
Windows 全局语音输入脚本
- 按鼠标 X1（后退键）开始录音，再按一次停止并转录
- 转录结果通过剪贴板 + Ctrl+V 输入到当前窗口
- 支持中英混合，模型常驻显存

依赖安装：
    pip install funasr modelscope sounddevice numpy pynput pyperclip
"""

import threading
import tempfile
import wave
import time

import numpy as np
import sounddevice as sd
import pyperclip
from pynput import mouse, keyboard
from funasr import AutoModel

# ── 模型加载（只执行一次，常驻显存） ────────────────────────────────────────
print("正在加载 SenseVoice 模型，首次运行需下载约 220MB...")
model = AutoModel(
    model="iic/SenseVoiceSmall",
    device="cuda",
    dtype="float16",
    disable_update=True,
)
print("模型加载完成，按 X1（鼠标后退键）开始录音")

# ── 全局状态 ─────────────────────────────────────────────────────────────────
SAMPLE_RATE = 16000
recording = False
processing = False          # 转录期间锁定，忽略 X1
audio_chunks: list[np.ndarray] = []
stream: sd.InputStream | None = None
lock = threading.Lock()

# ── 键盘控制器（用于模拟 Ctrl+V） ────────────────────────────────────────────
kb = keyboard.Controller()


# ── 音频回调 ──────────────────────────────────────────────────────────────────
def audio_callback(indata: np.ndarray, frames: int, time_info, status):
    if status:
        print(f"[sounddevice] {status}")
    audio_chunks.append(indata.copy())


# ── 转录与粘贴（在独立线程中运行，避免阻塞鼠标监听） ─────────────────────────
def transcribe_and_paste(audio_data: np.ndarray):
    global processing

    try:
        print("⏳ 转录中...")

        # 写入临时 WAV 文件（FunASR 接受文件路径或 numpy array）
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name

        with wave.open(tmp_path, "w") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # int16 = 2 bytes
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes((audio_data * 32767).astype(np.int16).tobytes())

        result = model.generate(
            input=tmp_path,
            language="auto",
            use_itn=True,       # 数字/标点反向归一化
        )

        import os
        os.unlink(tmp_path)

        if result and result[0].get("text"):
            import re
            text = result[0]["text"].strip()
            # 去掉 SenseVoice 可能附加的情感标签，如 <|HAPPY|>、<|zh|> 等
            text = re.sub(r"<\|[^|]+\|>", "", text).strip()

            print(f"✅ 识别结果：{text}")
            pyperclip.copy(text)

            # 短暂等待确保目标窗口焦点稳定
            time.sleep(0.1)

            # 模拟 Ctrl+V
            with kb.pressed(keyboard.Key.ctrl):
                kb.press("v")
                kb.release("v")
        else:
            print("（未识别到内容）")

    except Exception as e:
        print(f"[转录错误] {e}")
    finally:
        processing = False
        print("🟢 就绪，按 X1 开始新一轮录音")


# ── 录音开关 ──────────────────────────────────────────────────────────────────
def toggle_recording():
    global recording, processing, audio_chunks, stream

    with lock:
        if processing:
            # 转录期间忽略按键
            return

        if not recording:
            # ── IDLE → RECORDING ──
            audio_chunks = []
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                callback=audio_callback,
            )
            stream.start()
            recording = True
            print("🔴 录音中... 再按 X1 停止")

        else:
            # ── RECORDING → 转录 ──
            stream.stop()
            stream.close()
            stream = None
            recording = False
            processing = True

            if audio_chunks:
                audio_data = np.concatenate(audio_chunks, axis=0).flatten()
                t = threading.Thread(
                    target=transcribe_and_paste,
                    args=(audio_data,),
                    daemon=True,
                )
                t.start()
            else:
                processing = False
                print("（没有录到音频）")


# ── 鼠标监听 ──────────────────────────────────────────────────────────────────
def on_click(x, y, button, pressed):
    if button == mouse.Button.x1 and pressed:
        toggle_recording()


# ── 主入口 ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("监听鼠标 X1 键中，按 Ctrl+C 退出")
    with mouse.Listener(on_click=on_click) as listener:
        try:
            listener.join()
        except KeyboardInterrupt:
            print("\n已退出")
