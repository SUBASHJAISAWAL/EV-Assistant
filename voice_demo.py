#!/usr/bin/env python3
"""
voice_demo.py - Always-Active Hands-Free Bluetooth EV Assistant with:
1. Fast Whisper STT (greedy decoding -bs 1 -bo 1)
2. Piper Neural TTS (fast CLI binary + en_US-amy-low)
3. Direct Always-On Listening + Proactive Vehicle Alert Interruptions
"""
import os
import queue
import re
import subprocess
import sys
import threading
import time
import wave
import numpy as np
import requests
import sherpa_onnx

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from ev_assistant_v3 import WholeVehicleAssistant

# ---------------- BLUETOOTH, WHISPER & PIPER SETTINGS ----------------
HOME = os.path.expanduser("~")
BT_MAC = "E1:28:28:90:EA:98"
MIC = f"bluez_input.{BT_MAC}"
WHISPER = f"{HOME}/whisper.cpp/build/bin/whisper-cli"
WMODEL = f"{HOME}/whisper.cpp/models/ggml-base.en.bin"
VAD_MODEL = f"{HOME}/models/silero_vad.onnx"
PIPER_BIN = f"{HOME}/wakeword-env/bin/piper"
PIPER_MODEL = (
    f"{HOME}/models/piper/en_US-amy-low.onnx"
    if os.path.exists(f"{HOME}/models/piper/en_US-amy-low.onnx")
    else f"{HOME}/models/piper/en_US-lessac-medium.onnx"
)
OLLAMA = "http://localhost:11434"

PAUSE_SECONDS = 0.6
MIN_SPEECH = 0.5
SPEECH_RATE = 175
UTT_WAV = "/tmp/utt.wav"
TTS_WAV = "/tmp/tts.wav"

PROMPT = (
    "Tata Nexon EV assistant. Words: battery, state of charge, remaining range, "
    "kilometers, heater, air conditioning, tire pressure, P S I, motor temperature, "
    "charging, parking brake, fault code, P0A1F, C0031, simulate, reset."
)

CORRECTIONS = {
    r"\b(?:water might die|what are my die|what are might)\s+tire": "what are my tire",
    r"\btides?\b": "tire",
    r"\btyres?\b": "tire",
    r"\bstimulate\b": "simulate",
    r"\bregenerated braking\b": "regenerative braking",
}

IGNORE = {"thank you", "thanks", "you", "bye", "okay", "uh", "hmm", "fine", "yes", "no"}

audio_q = queue.Queue()
mic_until = 0.0
speaker_lock = threading.Lock()


def log(*msg):
    print(time.strftime("%H:%M:%S"), *msg, flush=True)


def run_cmd(cmd, timeout=20):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"ERROR: {e}"


# ---------------- 1. BLUETOOTH & OLLAMA PRE-WARM ----------------
def ensure_bluetooth():
    while "Connected: yes" not in run_cmd(f"bluetoothctl info {BT_MAC}"):
        log("Bluetooth speaker not connected. Trying to connect (make sure it is ON)...")
        run_cmd(f"bluetoothctl connect {BT_MAC}", timeout=25)
        time.sleep(3)
    log("Bluetooth speaker & mic connected!")


def wait_for_ollama():
    while True:
        try:
            requests.get(OLLAMA, timeout=3)
            requests.post(
                f"{OLLAMA}/api/embed",
                json={"model": "all-minilm", "input": "warmup", "keep_alive": "60m"},
                timeout=30,
            )
            requests.post(
                f"{OLLAMA}/api/chat",
                json={"model": "ev-assistant", "messages": [], "keep_alive": "60m"},
                timeout=60,
            )
            log("Ollama AI & embedding models pre-loaded in RAM!")
            return
        except Exception:
            log("Waiting for Ollama to start...")
            time.sleep(3)


# ---------------- 2. BLUETOOTH SPEAKER OUTPUT (PIPER + FALLBACK) ----------------
def clean_for_speech(text):
    text = re.sub(r"[*#_`>]", "", text)
    n = r"(\d+(?:\.\d+)?)\s*"
    text = re.sub(n + r"°\s*C\b", r"\1 degrees Celsius", text)
    text = re.sub(n + r"%", r"\1 percent", text)
    text = re.sub(n + r"km/h", r"\1 kilometers per hour", text)
    text = re.sub(n + r"km\b", r"\1 kilometers", text)
    text = re.sub(n + r"kW\b", r"\1 kilowatts", text)
    text = re.sub(n + r"psi\b", r"\1 P S I", text, flags=re.I)
    text = re.sub(n + r"V\b", r"\1 volts", text)
    text = re.sub(n + r"A\b", r"\1 amps", text)
    return text.lstrip("- ").strip()


def synthesize_wav(spoken_text: str) -> bool:
    if os.path.exists(PIPER_MODEL) and os.path.exists(PIPER_BIN):
        res = subprocess.run(
            [PIPER_BIN, "-m", PIPER_MODEL, "-f", TTS_WAV],
            input=spoken_text,
            text=True,
            capture_output=True,
            timeout=15,
        )
        if res.returncode == 0 and os.path.exists(TTS_WAV):
            return True
        log("Piper TTS failed, falling back to espeak-ng:", res.stderr.strip())

    res = subprocess.run(
        ["espeak-ng", "-v", "en-us", "-s", str(SPEECH_RATE), "-w", TTS_WAV, spoken_text],
        timeout=15,
    )
    return res.returncode == 0


def speak_bluetooth(text):
    """Thread-safe TTS playback that mutes the mic while speaking."""
    global mic_until
    spoken = clean_for_speech(text)
    if not spoken:
        return

    with speaker_lock:
        log("SPEAKING:", spoken)
        mic_until = time.time() + 3600
        try:
            if synthesize_wav(spoken):
                subprocess.run(["pw-play", TTS_WAV], timeout=90)
        except Exception as e:
            log("Speaker error:", e)
        finally:
            mic_until = time.time() + 0.6


# ---------------- 3. BLUETOOTH MICROPHONE INPUT ----------------
def mic_reader():
    while True:
        proc = subprocess.Popen(
            ["pw-record", "--target", MIC, "--rate", "16000", "--channels", "1", "--format", "s16", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        first = True
        try:
            while True:
                data = proc.stdout.read(3200)
                if not data:
                    break
                if first:
                    first = False
                    if data[:4] == b"RIFF":
                        idx = data.find(b"data")
                        if idx >= 0:
                            data = data[idx + 8 :]
                if time.time() < mic_until:
                    continue
                audio_q.put(data)
        except Exception as e:
            log("Mic error:", e)
        finally:
            proc.kill()
        log("Mic disconnected - retrying in 3s...")
        time.sleep(3)


def drain_mic():
    while not audio_q.empty():
        try:
            audio_q.get_nowait()
        except queue.Empty:
            break


# ---------------- 4. FAST SPEECH TO TEXT (WHISPER.CPP GREEDY) ----------------
def transcribe(samples):
    pad = np.zeros(4800, dtype=np.float32)
    pcm = (np.clip(np.concatenate([pad, samples, pad]), -1, 1) * 32767).astype(np.int16)
    with wave.open(UTT_WAV, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())

    r = subprocess.run(
        [WHISPER, "-m", WMODEL, "-f", UTT_WAV, "-nt", "-t", "4", "-bs", "1", "-bo", "1", "--prompt", PROMPT],
        capture_output=True,
        text=True,
    )
    text = re.sub(r"[\[\(][^\]\)]*[\]\)]", " ", r.stdout)
    text = " ".join(text.split())
    for pattern, repl in CORRECTIONS.items():
        text = re.sub(pattern, repl, text, flags=re.I)
    return text


# ---------------- 5. PROACTIVE VEHICLE ALERT MONITOR ----------------
class AlertMonitor:
    """Watches WholeVehicleTwin warnings and speaks immediately when a new alert triggers."""

    def __init__(self, assistant: WholeVehicleAssistant):
        self.assistant = assistant
        self.announced: set[str] = set()
        self._stop_event = threading.Event()

    def check_and_announce(self):
        snap = self.assistant.twin.get_snapshot()
        current_warnings = set(snap.get("diagnostics", {}).get("warnings", []))

        self.announced &= current_warnings

        new_warnings = [w for w in current_warnings if w not in self.announced]
        if new_warnings:
            self.announced.update(new_warnings)
            alert_msg = "Vehicle alert! " + ". ".join(new_warnings) + "."
            log("PROACTIVE ALERT INTERRUPT:", alert_msg)
            speak_bluetooth(alert_msg)
            drain_mic()

    def start(self):
        def _loop():
            while not self._stop_event.is_set():
                try:
                    self.check_and_announce()
                except Exception as e:
                    log("AlertMonitor error:", e)
                self._stop_event.wait(1.0)

        threading.Thread(target=_loop, daemon=True).start()

    def stop(self):
        self._stop_event.set()


# ---------------- 6. HANDLE ONE VOICE QUESTION ----------------
def handle_voice_query(seg, assistant: WholeVehicleAssistant, alerts: AlertMonitor):
    dur = len(seg) / 16000.0
    if dur < MIN_SPEECH:
        return

    t0 = time.time()
    question = transcribe(seg)
    stt_sec = time.time() - t0

    clean = question.lower().strip(" .,!?")
    if len(clean.split()) < 2 or clean in IGNORE:
        log("(Ignored background noise):", repr(question))
        return

    log(f'YOU SAID: "{question}" (STT took {stt_sec:.1f}s)')

    # Voice demo shortcuts to inject or clear faults hands-free
    if any(w in clean for w in ("simulate", "inject fault", "test fault")):
        assistant.twin.inject_fault("low_tire")
        assistant.twin.inject_fault("becm_fault")
        alerts.check_and_announce()
        return

    if any(w in clean for w in ("reset", "clear fault", "normal")):
        assistant.twin.inject_fault("clear")
        alerts.announced.clear()
        speak_bluetooth("All vehicle faults cleared. Systems back to normal.")
        return

    res = assistant.ask(question, speak_response=False)
    log(
        f"AI ANSWER ({res['total_pipeline_ms']} ms | Sources: {res['sources']}): "
        f"{res['answer']}"
    )
    speak_bluetooth(res["answer"])


# ---------------- 7. MAIN LOOP ----------------
def main():
    log("=== STARTING ALWAYS-ACTIVE WHOLE-VEHICLE VOICE ASSISTANT ===")
    ensure_bluetooth()
    wait_for_ollama()

    # Set use_simulated_telemetry=True if you want live sensor questions to use digital twin values
    assistant = WholeVehicleAssistant(use_simulated_telemetry=True)
    assistant.start_vehicle_stream()

    alerts = AlertMonitor(assistant)
    alerts.start()

    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = VAD_MODEL
    cfg.silero_vad.threshold = 0.5
    cfg.silero_vad.min_silence_duration = PAUSE_SECONDS
    cfg.silero_vad.min_speech_duration = 0.25
    cfg.sample_rate = 16000
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)

    threading.Thread(target=mic_reader, daemon=True).start()
    time.sleep(1.5)

    speak_bluetooth("Hello! Your E V assistant is ready.")
    drain_mic()
    vad.reset()
    log("ALWAYS-ACTIVE LISTENING... Speak into your Bluetooth mic now!")

    buf = b""
    try:
        while True:
            try:
                buf += audio_q.get(timeout=1)
            except queue.Empty:
                continue

            while len(buf) >= 1024:
                chunk = np.frombuffer(buf[:1024], dtype=np.int16).astype(np.float32) / 32768.0
                buf = buf[1024:]
                vad.accept_waveform(chunk)

            if not vad.empty():
                seg = np.array(vad.front.samples, dtype=np.float32)
                vad.pop()
                try:
                    handle_voice_query(seg, assistant, alerts)
                except Exception as e:
                    log("ERROR:", e)
                    speak_bluetooth("Sorry, something went wrong. Please ask again.")
                drain_mic()
                vad.reset()
                buf = b""
                log("LISTENING...")
    except KeyboardInterrupt:
        log("Stopping demo...")
    finally:
        alerts.stop()
        assistant.stop_vehicle_stream()


if __name__ == "__main__":
    main()