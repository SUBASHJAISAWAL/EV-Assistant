# Offline Whole-Vehicle EV Voice Assistant on Raspberry Pi 5

> **Development of a Generative AI Assistant for EV Battery Maintenance Using Edge Computing**
> Department of Computer Science and Engineering, B.M.S. College of Engineering, Bengaluru

An edge-AI, 100% offline in-vehicle voice assistant designed for Electric Vehicles (EVs) running locally on a **Raspberry Pi 5**. Combining real-time multi-subsystem vehicle telemetry, an offline Retrieval-Augmented Generation (RAG) engine grounded in official OEM manuals and SAE J1979 diagnostic trouble codes (DTCs), and a local Small Language Model (`Qwen 2.5 1.5B` via Ollama), the assistant provides low-latency, hallucination-resistant spoken diagnostics without cloud connectivity.

---

## Project Team

**Institution:** B.M.S. College of Engineering, Bengaluru
**Department:** Department of Computer Science and Engineering (CSE), BMSCE

### Team Members

| Name | USN |
| :--- | :--- |
| Subash Jaisawal | 1BF24CS301 |
| Suryansh Singh | 1BF24CS309 |
| Rohit Kumawat | 1BF24CS256 |
| Sudhir Upadhaya | 1BF24CS304 |

### Project Mentor

**Dr. Umadevi V**
Professor, Department of Computer Science and Engineering
B.M.S. College of Engineering, Bengaluru

---

## Key Features

* **100% Offline Edge Execution:** Runs speech detection, speech-to-text, vector retrieval, LLM reasoning, and text-to-speech entirely on a Raspberry Pi 5 (8 GB RAM) with zero internet dependency.
* **Whole-Vehicle Digital Twin (5 Subsystems):** Models **Battery** (SoC, SoH, voltage, current, HVAC-adjusted dynamic range), **Powertrain** (motor/inverter temperature, traction power, regenerative braking), **Chassis** (speed, per-wheel tire pressure in PSI), **HVAC** (AC and resistive heater power draw), and **Diagnostics** (active SAE DTCs and plain-English alerts).
* **Real-World EV Telemetry Replay:** Streams 476,308 normalized pure-EV telemetry rows extracted from the University of Michigan **Vehicle Energy Dataset (VED)** at $1\text{ Hz}$.
* **Cached Hybrid Offline RAG:** Combines exact SAE J1979 / ISO 15031-6 DTC matching with neural semantic search (`all-minilm` 384-d embeddings) across all 336 pages of the **Tata Nexon.ev Owner's Manual** (896 total chunks cached on disk for sub-$40\text{ ms}$ retrieval).
* **Smart Context Routing & Alert-First Grounding:** Automatically bypasses manual retrieval for pure live-sensor queries and prioritizes active fault codes and warnings at the top of the prompt to eliminate 1.5B-parameter hallucinations.
* **Hands-Free Bluetooth Audio Loop:** Integrates PipeWire/BlueZ audio routing with `Sherpa-ONNX` (`Silero VAD`), `whisper.cpp`, and `espeak-ng`, including automatic microphone muting during speech playback to prevent self-echo.

---

## System Architecture

```text
+-----------------------------------------------------------------------------------+
|                        RASPBERRY PI 5 (Debian 13 / 8 GB RAM)                      |
|                                                                                   |
|  [Bluetooth Mic] ---> PipeWire (16 kHz) ---> Sherpa-ONNX (Silero VAD)             |
|                                                    |                              |
|                                                    v                              |
|                                         whisper.cpp (base.en)                     |
|                                                    | (Transcribed Query)          |
|                                                    v                              |
|  [VED EV CSV (476k rows)] ---> VEDDatasetStreamer (1 Hz) ---> WholeVehicleTwin    |
|                                                                    |              |
|  [Tata Nexon.ev PDF + SAE DTCs] ---> OfflineVehicleRAG (<40 ms) ---+              |
|                                                                    |              |
|                                                                    v              |
|                                                     Smart Prompt & Alert Router   |
|                                                                    |              |
|                                                                    v              |
|                                                      Ollama (Qwen 2.5 1.5B)       |
|                                                                    |              |
|  [Bluetooth Speaker] <--- pw-play <--- espeak-ng <-----------------+              |
+-----------------------------------------------------------------------------------+
```

---

## Hardware & Software Stack

| Component | Technology / Specification | Role in Pipeline |
| :--- | :--- | :--- |
| **Compute Hardware** | Raspberry Pi 5 (Quad-Core Cortex-A76, 8 GB RAM) | Local edge inference host |
| **Operating System** | Raspberry Pi OS 64-bit (Debian 13 Trixie) | Host OS and desktop autostart |
| **Python Environment** | Python 3.13 (`wakeword-env` venv) | Core orchestration and data processing |
| **Audio Subsystem** | PipeWire, WirePlumber, BlueZ | Bluetooth headset/speaker I/O routing |
| **Voice Activity Detection** | Sherpa-ONNX + `silero_vad.onnx` | Real-time speech boundary detection |
| **Speech-to-Text (STT)** | `whisper.cpp` (`ggml-base.en.bin`) | Local 4-thread speech transcription |
| **Language Model (LLM)** | Ollama (`Qwen 2.5 1.5B` / `ev-assistant`) | Grounded natural-language reasoning |
| **Embeddings & RAG** | Ollama `all-minilm` + NumPy cosine search | Cached manual and DTC retrieval |
| **Text-to-Speech (TTS)** | `espeak-ng` + `pw-play` | Low-latency offline voice synthesis |

---

## Repository Structure

```text
ev_project/
├── data/
│   ├── ved_ev_normalized.csv          # 476,308 normalized pure-EV telemetry rows (generated)
│   ├── rag_corpus.json                # Cached text chunks from OEM PDF + SAE DTCs (generated)
│   ├── rag_embeddings.npz             # Cached 384-d all-minilm vector index (generated)
│   └── paper_benchmark_fast.csv       # Stage-by-stage latency & throughput logs (generated)
├── manuals/
│   └── tata_nexon_ev.pdf              # Official Tata Nexon.ev Owner's Manual (336 pages)
├── get_dataset.py                     # Downloads, extracts (.7z), filters & normalizes VED EV data
├── vehicle_sim.py                     # WholeVehicleTwin: 5-subsystem state & dynamic range model
├── dataset_sim.py                     # VEDDatasetStreamer: 1 Hz background telemetry replay
├── knowledge.py                       # OfflineVehicleRAG: PDF parser, SAE DTCs & cached vector index
├── ev_assistant_v3.py                 # WholeVehicleAssistant: smart routing, Ollama LLM & benchmarking
├── voice_demo.py                      # End-to-end Bluetooth voice loop (VAD -> STT -> LLM -> TTS)
└── README.md                          # Project documentation
```

---

## Installation & Setup

### 1. Prerequisites
Ensure the following are installed and configured on your Raspberry Pi 5:
* **Ollama** running locally (`http://localhost:11434`) with `qwen2.5:1.5b` (or your custom `ev-assistant` model) and `all-minilm` pulled:
  ```bash
  ollama pull qwen2.5:1.5b
  ollama pull all-minilm
  ```
* **`whisper.cpp`** built at `~/whisper.cpp/build/bin/whisper-cli` with `~/whisper.cpp/models/ggml-base.en.bin`.
* **Silero VAD** ONNX model saved at `~/models/silero_vad.onnx`.
* **System Audio Tools:** `espeak-ng`, `pipewire`, and `bluez`.

### 2. Python Environment Setup
Activate your Python 3.13 virtual environment (`wakeword-env`) and install the required Python packages:
```bash
source ~/wakeword-env/bin/activate
pip install numpy requests pandas openpyxl py7zr pypdf sherpa-onnx sounddevice
```

### 3. Prepare Datasets & Official OEM Manual
1. **Download & Normalize VED Telemetry:**
   Run `get_dataset.py` to download the University of Michigan Vehicle Energy Dataset, extract the `.7z` archives, filter pure Battery Electric Vehicles (`VehId` 10, 455, and 541), and save `data/ved_ev_normalized.csv`:
   ```bash
   python ~/ev_project/get_dataset.py
   ```
2. **Add Official Owner's Manual:**
   Place your official EV owner's manual PDF (e.g., `tata_nexon_ev.pdf`) inside `~/ev_project/manuals/`.
3. **Build the Offline RAG Cache:**
   Run `knowledge.py` once to chunk the PDF, combine it with the SAE J1979 DTC table, and cache `rag_corpus.json` and `rag_embeddings.npz`:
   ```bash
   python ~/ev_project/knowledge.py
   ```

---

## Running the Assistant

### Option A: Automated Integration & Benchmark Test (No Audio Hardware Required)
Verify telemetry streaming, OEM manual retrieval, fault injection, and CSV latency logging:
```bash
python ~/ev_project/ev_assistant_v3.py
```

### Option B: Live Hands-Free Bluetooth Voice Demo
1. Power on your Bluetooth speaker/headset and update `BT_MAC` in `voice_demo.py` if using a different device MAC address.
2. Launch the voice assistant:
   ```bash
   python ~/ev_project/voice_demo.py
   ```
3. Once you hear *"Hello! Your whole vehicle EV assistant is ready..."*, try these spoken commands:
   * **Live Range & HVAC Query:** *"How much driving range is left right now and is the heater affecting it?"*
   * **OEM Manual Procedure:** *"What must I engage before charging the high voltage battery?"*
   * **Hands-Free Fault Simulation:** *"Simulate fault"* (injects low rear-left tire pressure at $27.5\text{ PSI}$ and `DTC P0A1F`)
   * **Whole-Vehicle Diagnosis:** *"Check the entire vehicle status, are there any active fault codes?"*
   * **Clear Simulated Faults:** *"Reset"* or *"Clear fault"*

---

## Edge Performance Benchmarks (Raspberry Pi 5)

Measured locally on a Raspberry Pi 5 (8 GB RAM, Cortex-A76 CPU, passive/active cooler, no thermal throttling at $47.7^\circ\text{C}$):

| Pipeline Stage / Metric | Measured Performance | Notes |
| :--- | :--- | :--- |
| **RAG Index Cold-Load (Disk Cache)** | $< 15\text{ ms}$ | Loads 896 pre-chunked vectors with 0 PDF re-reads |
| **Per-Query RAG Retrieval Latency** | $8.3\text{ ms} - 35.8\text{ ms}$ | Hybrid exact-DTC + `all-minilm` cosine search |
| **LLM Generation Throughput** | $10.6 - 12.0\text{ tokens/s}$ | `Qwen 2.5 1.5B` (`num_ctx=512`, pinned in RAM) |
| **System Memory Footprint** | $\approx 2.1\text{ GB} / 7.9\text{ GB}$ | Leaves $> 5.7\text{ GB}$ headroom for UI/dashboard |
| **SoC Operating Temperature** | $47.7^\circ\text{C}$ (`0x0`) | Zero frequency throttling under continuous load |

---

## Roadmap

* [x] Pure-EV telemetry extraction and normalization from University of Michigan VED (`get_dataset.py`)
* [x] 5-subsystem whole-vehicle digital twin with dynamic HVAC range modeling (`vehicle_sim.py`, `dataset_sim.py`)
* [x] Cached hybrid offline RAG combining Tata Nexon.ev manual PDF and SAE J1979 DTCs (`knowledge.py`)
* [x] Alert-first context routing and stage-level latency logging (`ev_assistant_v3.py`)
* [x] Real-time Bluetooth voice pipeline integration (`voice_demo.py`)
* [ ] FastAPI + WebSocket infotainment dashboard for real-time telemetry visualization
* [ ] Optional QLoRA fine-tuning of `Qwen 2.5 1.5B` on Google Colab for domain-specific style alignment
* [ ] Expanded 50-query ablation benchmark and in-cabin acoustic noise (WER) evaluation

---

## Datasets & Academic Citations

If you use this codebase or methodology in your research, please cite the underlying datasets and standards:

1. **Vehicle Energy Dataset (VED):**
   ```bibtex
   @article{oh2020ved,
     author={Oh, Geunseob and Leblanc, David J. and Peng, Huei},
     journal={IEEE Transactions on Intelligent Transportation Systems},
     title={Vehicle Energy Dataset (VED), A Large-Scale Dataset for Vehicle Energy Consumption Research},
     year={2020},
     volume={23},
     number={4},
     pages={3302--3312},
     doi={10.1109/TITS.2020.3035596}
   }
   ```
2. **Diagnostic Standards:** SAE International Standard J1979 / ISO 15031-6 (On-Board Diagnostic Trouble Codes for Electric & Hybrid Powertrains).
3. **OEM Technical Documentation:** Tata Passenger Electric Mobility Ltd., *Tata Nexon.ev Owner's Manual* (used locally for offline RAG evaluation).


---

## 🎥 Project Demonstration

Click the thumbnail below to watch our project presentation.

[![EV Battery Maintenance – Project Presentation](https://img.youtube.com/vi/_ziGOJfLxFY/maxresdefault.jpg)](https://youtu.be/_ziGOJfLxFY)

**▶️ Watch Project Presentation:**  
https://youtu.be/_ziGOJfLxFY

---
