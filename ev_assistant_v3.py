import csv, os, re, subprocess, sys, time
from typing import Any
import requests

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.expanduser("~/ev_project")
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from vehicle_sim import WholeVehicleTwin
from dataset_sim import VEDDatasetStreamer
from knowledge import OfflineVehicleRAG
from sensor_gate import evaluate_query


def _has_word(text: str, words: tuple[str, ...]) -> bool:
    return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)


class WholeVehicleAssistant:
    def __init__(self, ollama_url="http://localhost:11434", preferred_models=("ev-assistant", "qwen2.5:1.5b"), csv_path="~/ev_project/data/ved_ev_normalized.csv", log_csv_path="~/ev_project/data/paper_benchmark_fast.csv", use_simulated_telemetry=True):
        self.ollama_url = ollama_url.rstrip("/")
        self.log_csv_path = os.path.expanduser(log_csv_path)
        self.use_simulated_telemetry = use_simulated_telemetry
        self.model_name = self._resolve_ollama_model(preferred_models)
        self.piper_bin = os.path.expanduser("~/wakeword-env/bin/piper")
        amy = os.path.expanduser("~/models/piper/en_US-amy-low.onnx")
        lessac = os.path.expanduser("~/models/piper/en_US-lessac-medium.onnx")
        self.piper_model = amy if os.path.exists(amy) else lessac
        print("[Init 1/3] Starting Whole-Vehicle Digital Twin...", flush=True)
        self.twin = WholeVehicleTwin(battery_capacity_kwh=30.2, rated_wh_per_km=145.0)
        print("[Init 2/3] Loading VED EV telemetry dataset...", flush=True)
        self.streamer = VEDDatasetStreamer(csv_path, self.twin, hz=1.0)
        print("[Init 3/3] Loading cached Tata Nexon.ev + SAE DTC RAG index...", flush=True)
        self.rag = OfflineVehicleRAG(ollama_url=self.ollama_url)

    def _resolve_ollama_model(self, preferred_models):
        try:
            resp = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            resp.raise_for_status()
            installed = [m["name"] for m in resp.json().get("models", [])]
            for c in preferred_models:
                for inst in installed:
                    if inst == c or inst.startswith(f"{c}:"):
                        print(f"[LLM Init OK] Using Ollama model: '{inst}'", flush=True)
                        return inst
            if installed:
                return installed[0]
        except Exception:
            pass
        return preferred_models[0]

    def start_vehicle_stream(self):
        self.streamer.start()

    def stop_vehicle_stream(self):
        self.streamer.stop()

    def speak(self, text: str) -> float:
        t0 = time.perf_counter()
        tmp_wav = "/tmp/assistant_tts.wav"
        if os.path.exists(self.piper_model) and os.path.exists(self.piper_bin):
            res = subprocess.run([self.piper_bin, "-m", self.piper_model, "-f", tmp_wav], input=text, text=True, capture_output=True, check=False)
            if res.returncode == 0 and os.path.exists(tmp_wav):
                subprocess.run(["pw-play", tmp_wav], check=False)
                return round((time.perf_counter() - t0) * 1000.0, 2)
        subprocess.run(["espeak-ng", "-s", "165", text], check=False)
        return round((time.perf_counter() - t0) * 1000.0, 2)

    def _direct_telemetry_answer(self, query: str, state: dict[str, Any]) -> str | None:
        q = query.lower()
        d = state["diagnostics"]
        if d["active_dtcs"] or d["warnings"]:
            return None

        q_norm = (
            q.replace("state of charge", "soc")
            .replace("how much", "what")
            .replace("how many", "what")
            .replace("how fast", "what speed")
            .replace("before recharging", "")
        )
        blocked = (
            "charge", "charging", "manual", "code", "dtc", "fault", "p0", "c0",
            "warning", "lamp", "brake", "epb", "how", "improve", "increase",
            "tips", "recommended", "mode", "modes", "regen", "regenerative",
            "coolant", "service", "safety", "port", "why", "fix", "action",
            "should", "engage", "12v", "12-volt", "auxiliary", "flat", "happens",
            "towed", "towing", "flood", "flooded", "water", "park", "parking",
            "storage", "jump", "turtle", "icon", "smart key", "hill", "oil",
        )
        if _has_word(q_norm, blocked):
            return None

        b, p, c, h = state["battery"], state["powertrain"], state["chassis"], state["hvac"]
        tires = c["tire_psi"]

        if _has_word(q_norm, ("tire", "tyre", "tires", "tyres", "psi", "pressure", "pressures")):
            return f"Your tire pressures are front-left {tires['FL']} PSI, front-right {tires['FR']} PSI, rear-left {tires['RL']} PSI, and rear-right {tires['RR']} PSI."
        if _has_word(q_norm, ("range", "kilometers", "km", "battery", "soc", "charge level")):
            return f"Your battery state of charge is {b['soc_percent']}% with an estimated driving range of {b['estimated_range_km']} kilometers."
        if _has_word(q_norm, ("motor", "temperature", "temp", "inverter", "overheating")):
            return f"Motor temperature is {p['motor_temp_c']} degrees Celsius and inverter temperature is {p['inverter_temp_c']} degrees Celsius."
        if _has_word(q_norm, ("ac", "air conditioning", "air conditioner", "heater", "hvac", "climate")):
            ac_state = "on" if h["ac_power_kw"] > 0.05 else "off"
            ht_state = "on" if h["heater_power_kw"] > 0.05 else "off"
            return f"Air conditioning is {ac_state} at {h['ac_power_kw']} kilowatts, and the heater is {ht_state} at {h['heater_power_kw']} kilowatts."
        if _has_word(q_norm, ("speed", "power", "voltage", "current")):
            return f"Vehicle speed is {c['speed_kmh']} kilometers per hour, traction power is {p['motor_power_kw']} kilowatts, and pack voltage is {b['hv_voltage_v']} volts."
        return None

    def _format_telemetry_brief(self, state: dict[str, Any]) -> str:
        b, p, c, h, d = state["battery"], state["powertrain"], state["chassis"], state["hvac"], state["diagnostics"]
        tires = c["tire_psi"]
        lines = []
        if d["active_dtcs"] or d["warnings"]:
            lines.append(f"CRITICAL ALERT - ACTIVE FAULT CODES DETECTED: {', '.join(d['active_dtcs']) or 'None'}")
            lines.append(f"CRITICAL ALERT - ACTIVE WARNINGS: {'; '.join(d['warnings']) or 'None'}")
        else:
            lines.append("VEHICLE HEALTH: Normal (0 active fault codes)")
        lines.extend([
            f"Battery: SoC={b['soc_percent']}%, SoH={b['soh_percent']}%, Voltage={b['hv_voltage_v']}V, Current={b['hv_current_a']}A, Range={b['estimated_range_km']}km",
            f"Tires: Front-Left={tires['FL']} PSI, Front-Right={tires['FR']} PSI, Rear-Left={tires['RL']} PSI, Rear-Right={tires['RR']} PSI",
            f"Drive & Climate: Speed={c['speed_kmh']} km/h, MotorTemp={p['motor_temp_c']}C, MotorPower={p['motor_power_kw']}kW, Regen={p['regen_active']}, AC={h['ac_power_kw']}kW, Heater={h['heater_power_kw']}kW",
        ])
        return "\n".join(lines)

    def _clean_spoken_output(self, text: str) -> str:
        text = re.split(r"DRIVER QUESTION:|VEHICLE STATUS:|MANUAL CONTEXT:", text, flags=re.IGNORECASE)[0]
        text = re.sub(r"\[[^\]]*\.pdf[^\]]*\]", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\([^\)]*\.pdf[^\)]*\)", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\b([a-zA-Z]{4,})1\b", r"\1", text)
        text = re.sub(r"\s+\d{1,2}\.\s+", " ", text)
        text = " ".join(text.split()).strip()
        if text and text[-1] not in ".!?":
            last_end = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
            if last_end > 25:
                text = text[: last_end + 1]
        return text

    def ask(self, user_query: str, speak_response: bool = False) -> dict[str, Any]:
        t_start = time.perf_counter()
        state = self.twin.get_snapshot()

        t0 = time.perf_counter()
        direct_answer = self._direct_telemetry_answer(user_query, state)
        telemetry_ms = (time.perf_counter() - t0) * 1000.0
        if direct_answer is not None:
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            tts_ms = self.speak(direct_answer) if speak_response else 0.0
            res = {"query": user_query, "answer": direct_answer, "sources": "Live Telemetry Direct", "telemetry_ms": round(telemetry_ms, 2), "rag_ms": 0.0, "llm_load_ms": 0.0, "llm_prompt_eval_ms": 0.0, "llm_gen_ms": 0.0, "llm_wall_ms": 0.0, "output_tokens": 0, "tokens_per_sec": 0.0, "total_pipeline_ms": total_ms, "tts_ms": tts_ms}
            self._append_benchmark_row(res)
            return res

        active_dtcs = state["diagnostics"]["active_dtcs"]
        has_fault = bool(active_dtcs or state["diagnostics"]["warnings"])
        gate_mode, processed_query = evaluate_query(user_query)
        if gate_mode == "fallback" and not self.use_simulated_telemetry and not self.streamer.running and not has_fault:
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            tts_ms = self.speak(processed_query) if speak_response else 0.0
            res = {"query": user_query, "answer": processed_query, "sources": "Sensor Gate (No Live OBD)", "telemetry_ms": 0.0, "rag_ms": 0.0, "llm_load_ms": 0.0, "llm_prompt_eval_ms": 0.0, "llm_gen_ms": 0.0, "llm_wall_ms": 0.0, "output_tokens": 0, "tokens_per_sec": 0.0, "total_pipeline_ms": total_ms, "tts_ms": tts_ms}
            self._append_benchmark_row(res)
            return res

        telemetry_brief = self._format_telemetry_brief(state)
        t1 = time.perf_counter()
        rag_hits = self.rag.retrieve(processed_query, active_dtcs=active_dtcs, top_k=2)
        retrieved_context = "\n".join([f"- {h['text'][:320]}" for h in rag_hits])
        sources_str = "; ".join([h["source"] for h in rag_hits])
        rag_ms = (time.perf_counter() - t1) * 1000.0

        is_hypothetical = bool(re.search(r"\bif\b.*\b(fault|dtc|code|warning|flat|flood)\b", processed_query.lower())) and not has_fault
        system_prompt = (
            "You are the onboard voice assistant for a pure battery-electric Tata Nexon EV (no gasoline or hybrid engine). "
            "Answer ONLY the specific question asked using MANUAL CONTEXT and VEHICLE STATUS. "
            "Never invent hybrid modes, gasoline engines, or jump-starting procedures. "
            "Speak in 1 to 2 complete, concise sentences without citing filenames or page numbers."
        )
        if is_hypothetical:
            user_payload = f"MANUAL CONTEXT:\n{retrieved_context}\n\nDRIVER HYPOTHETICAL SAFETY QUESTION: {processed_query}"
        else:
            user_payload = f"VEHICLE STATUS:\n{telemetry_brief}\n\nMANUAL CONTEXT:\n{retrieved_context}\n\nDRIVER QUESTION: {processed_query}"

        t2 = time.perf_counter()
        resp = requests.post(
            f"{self.ollama_url}/api/chat",
            json={
                "model": self.model_name,
                "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_payload}],
                "stream": False,
                "keep_alive": "60m",
                "options": {
                    "temperature": 0.1,
                    "repeat_penalty": 1.2,
                    "num_predict": 95,
                    "num_ctx": 1536,
                    "num_thread": 4,
                    "stop": ["DRIVER QUESTION:", "VEHICLE STATUS:", "MANUAL CONTEXT:", "\n\n"],
                },
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        llm_wall_ms = (time.perf_counter() - t2) * 1000.0
        answer_text = self._clean_spoken_output(data["message"]["content"])

        eval_ns = data.get("eval_duration", 0)
        eval_tokens = data.get("eval_count", 0)
        res = {"query": user_query, "answer": answer_text, "sources": sources_str, "telemetry_ms": round(telemetry_ms, 2), "rag_ms": round(rag_ms, 2), "llm_load_ms": round(data.get("load_duration", 0) / 1e6, 2), "llm_prompt_eval_ms": round(data.get("prompt_eval_duration", 0) / 1e6, 2), "llm_gen_ms": round(eval_ns / 1e6, 2), "llm_wall_ms": round(llm_wall_ms, 2), "output_tokens": eval_tokens, "tokens_per_sec": round((eval_tokens / (eval_ns / 1e9)) if eval_ns > 0 else 0.0, 2), "total_pipeline_ms": round((time.perf_counter() - t_start) * 1000.0, 2), "tts_ms": self.speak(answer_text) if speak_response else 0.0}
        self._append_benchmark_row(res)
        return res

    def _append_benchmark_row(self, row: dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.log_csv_path), exist_ok=True)
        exists = os.path.exists(self.log_csv_path)
        with open(self.log_csv_path, mode="a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not exists:
                w.writeheader()
            w.writerow(row)
