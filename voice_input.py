"""
Windows 全局语音输入脚本
- 按鼠标 X1（后退键）开始录音，再按一次停止并转录
- 转录结果通过剪贴板 + Ctrl+V 输入到当前窗口
- 支持中英混合，模型常驻显存

依赖安装：
    pip install funasr modelscope sounddevice numpy pynput pyperclip torchaudio
"""

import re
import threading
import time
import tkinter as tk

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

# ── 设备列表（启动时打印，方便选择正确的麦克风） ─────────────────────────────
print("\n可用录音设备：")
for i, dev in enumerate(sd.query_devices()):
    if dev["max_input_channels"] > 0:
        print(f"  [{i}] {dev['name']}")
print(f"当前默认：{sd.query_devices(kind='input')['name']}")
print("如需指定设备，修改脚本中的 DEVICE = None 改为设备编号\n")

# ── 全局状态 ─────────────────────────────────────────────────────────────────
SAMPLE_RATE = 16000
DEVICE = None          # None = 系统默认麦克风，改为设备编号可指定
MIN_RMS = 0.002        # 音量阈值，低于此值不转录（过滤纯噪音）
recording = False
processing = False
audio_chunks: list[np.ndarray] = []
stream: sd.InputStream | None = None
lock = threading.Lock()

kb = keyboard.Controller()


# ── 悬浮状态窗口 ──────────────────────────────────────────────────────────────
class StatusOverlay:
    IDLE       = ("● Ready",      "#4caf50", "#1a1a1a")
    RECORDING  = ("● REC",        "#f44336", "#1a0000")
    PROCESSING = ("⏳ ...",        "#ff9800", "#1a1200")

    def __init__(self):
        self.root = tk.Tk()
        self.root.overrideredirect(True)        # 无标题栏
        self.root.attributes("-topmost", True)  # 始终置顶
        self.root.attributes("-alpha", 0.88)

        # 右下角，离边缘 12px
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        self.root.geometry(f"110x28+{sw - 122}+{sh - 72}")

        self.label = tk.Label(
            self.root, text="● Ready",
            font=("Segoe UI", 10, "bold"),
            fg="#4caf50", bg="#1a1a1a",
            padx=10,
        )
        self.label.pack(fill=tk.BOTH, expand=True)
        self.root.after(120, self._poll)

    def _poll(self):
        if processing:
            text, fg, bg = self.PROCESSING
        elif recording:
            text, fg, bg = self.RECORDING
        else:
            text, fg, bg = self.IDLE

        self.label.config(text=text, fg=fg, bg=bg)
        self.root.after(120, self._poll)

    def run(self):
        self.root.mainloop()


# ── 音频回调 ──────────────────────────────────────────────────────────────────
def audio_callback(indata: np.ndarray, frames: int, time_info, status):
    if status:
        print(f"[sounddevice] {status}")
    audio_chunks.append(indata.copy())


# ── 转录与粘贴 ────────────────────────────────────────────────────────────────
def transcribe_and_paste(audio_data: np.ndarray):
    global processing

    try:
        print("⏳ 转录中...")

        result = model.generate(
            input=audio_data,
            cache={},
            language="auto",
            use_itn=True,
            fs=SAMPLE_RATE,
        )

        if result and result[0].get("text"):
            text = re.sub(r"<\|[^|]+\|>", "", result[0]["text"]).strip()
            print(f"✅ 识别结果：{text}")
            pyperclip.copy(text)
            time.sleep(0.1)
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
            return

        if not recording:
            audio_chunks = []
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                device=DEVICE,
                callback=audio_callback,
            )
            stream.start()
            recording = True
            print("🔴 录音中... 再按 X1 停止")

        else:
            stream.stop()
            stream.close()
            stream = None
            recording = False
            processing = True

            if audio_chunks:
                audio_data = np.concatenate(audio_chunks, axis=0).flatten()
                rms = float(np.sqrt(np.mean(audio_data ** 2)))
                if rms < MIN_RMS:
                    processing = False
                    print(f"（音量太低 rms={rms:.4f}，跳过转录）")
                else:
                    threading.Thread(
                        target=transcribe_and_paste,
                        args=(audio_data,),
                        daemon=True,
                    ).start()
            else:
                processing = False
                print("（没有录到音频）")


# ── 鼠标监听（在独立线程运行，主线程留给 tkinter） ────────────────────────────
def on_click(x, y, button, pressed):
    if button == mouse.Button.x1 and pressed:
        toggle_recording()

def start_listener():
    with mouse.Listener(on_click=on_click) as listener:
        listener.join()


# ── 主入口 ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    threading.Thread(target=start_listener, daemon=True).start()
    print("监听鼠标 X1 键中，关闭悬浮窗退出")
    StatusOverlay().run()
