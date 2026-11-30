#!/usr/bin/env python3
"""
terminal_sim_test.py - Full 24-case terminal simulation for Tata Nexon EV Assistant.
Tests Live Telemetry Direct (<5ms), OEM Manual RAG, Fault Injection/Override, and Reset
without triggering Bluetooth audio.
"""
import sys
import time

sys.path.insert(0, "/home/ev-pi/ev_project")
from ev_assistant_v3 import WholeVehicleAssistant


def run_case(assistant, idx, label, query):
    res = assistant.ask(query, speak_response=False)
    print(f"[{idx:02d}] ({label}) | {res['total_pipeline_ms']:7.2f} ms | Source: {res['sources']}", flush=True)
    print(f"     Q: {query}", flush=True)
    print(f"     A: {res['answer']}\n", flush=True)


def main():
    print("=== INITIALIZING TATA NEXON EV TERMINAL SIMULATION ===", flush=True)
    assistant = WholeVehicleAssistant(use_simulated_telemetry=True)
    assistant.start_vehicle_stream()
    time.sleep(1.5)

    # --- SECTION 1: LIVE TELEMETRY DIRECT (<5 ms) ---
    print("\n--- SECTION 1: LIVE TELEMETRY DIRECT ---", flush=True)
    telemetry_cases = [
        ("Tire PSI", "What are my tire pressures?"),
        ("SoC & Range", "Check my battery state of charge and remaining range."),
        ("Motor/Inv Temp", "What is my motor and inverter temperature right now?"),
        ("HVAC Draw", "How much power are the AC and heater drawing?"),
        ("Speed & Volts", "What is my current speed and high-voltage pack voltage?"),
        ("Tyre Variant", "Give me my front-left and rear-right tyre PSI."),
    ]
    for i, (label, q) in enumerate(telemetry_cases, start=1):
        run_case(assistant, i, label, q)

    # --- SECTION 2: TATA NEXON EV MANUAL RAG ---
    print("\n--- SECTION 2: OEM MANUAL RAG (tata_nexon_ev.pdf) ---", flush=True)
    manual_cases = [
        ("EPB Before Charge", "What must I engage before charging the high voltage battery?"),
        ("Gun Release", "How do I release a locked charging gun from the charging port?"),
        ("Water Wading", "What should I do if my Nexon EV drives through deep water or gets flooded?"),
        ("Flatbed Towing", "How should this electric vehicle be towed in a breakdown?"),
        ("Spec vs Live PSI", "What are the recommended tire pressures for the Tata Nexon EV?"),
        ("Range Tips", "How can I increase my driving range and battery efficiency?"),
        ("Regen Braking", "What does regenerative braking do and how do I adjust its level?"),
        ("12V Aux Battery", "What happens if the 12-volt auxiliary battery runs flat?"),
        ("Service Interval", "What is the scheduled service interval for my Nexon EV?"),
        ("Long Storage", "What precautions should I take before parking the EV for a long duration?"),
    ]
    for i, (label, q) in enumerate(manual_cases, start=7):
        run_case(assistant, i, label, q)

    # --- SECTION 3: FAULT INJECTION, OVERRIDE & CLEAR ---
    print("\n--- SECTION 3: FAULT SIMULATION & OVERRIDE ---", flush=True)
    print("[17] Injecting simulated faults ('low_tire' + 'becm_fault')...", flush=True)
    assistant.twin.inject_fault("low_tire")
    assistant.twin.inject_fault("becm_fault")
    snap = assistant.twin.get_snapshot()
    print(f"     Active DTCs: {snap['diagnostics']['active_dtcs']} | Warnings: {snap['diagnostics']['warnings']}\n", flush=True)

    fault_cases = [
        ("Fault Override", "What are my tire pressures?"),
        ("DTC P0A1F", "What does fault code P0A1F mean and what action should I take?"),
        ("DTC C0031", "Explain diagnostic code C0031."),
    ]
    for i, (label, q) in enumerate(fault_cases, start=18):
        run_case(assistant, i, label, q)

    print("[21] Clearing all injected faults ('clear')...", flush=True)
    assistant.twin.inject_fault("clear")
    run_case(assistant, 21, "Post-Clear Check", "What are my tire pressures?")

    # --- SECTION 4: INTERACTIVE TERMINAL PROMPT MODE ---
    print("\n=== INTERACTIVE TERMINAL TEST MODE ===", flush=True)
    print("Type any question (or 'fault', 'clear', 'exit') to test live responses:\n", flush=True)
    try:
        while True:
            user_in = input("Driver > ").strip()
            if not user_in:
                continue
            if user_in.lower() in ("exit", "quit", "q"):
                break
            if user_in.lower() == "fault":
                assistant.twin.inject_fault("low_tire")
                assistant.twin.inject_fault("becm_fault")
                print("  [Simulated low_tire + becm_fault active]\n", flush=True)
                continue
            if user_in.lower() == "clear":
                assistant.twin.inject_fault("clear")
                print("  [All faults cleared]\n", flush=True)
                continue
            res = assistant.ask(user_in, speak_response=False)
            print(f"  [{res['total_pipeline_ms']:.2f} ms | {res['sources']}] {res['answer']}\n", flush=True)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        assistant.stop_vehicle_stream()
        print("Simulation stopped cleanly.", flush=True)


if __name__ == "__main__":
    main()
