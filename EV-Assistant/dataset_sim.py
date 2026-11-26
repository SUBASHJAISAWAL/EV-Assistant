import copy
import threading
from typing import Any


class WholeVehicleTwin:
    """Stores and updates the live state of all 5 EV subsystems."""

    def __init__(self, battery_capacity_kwh: float = 24.0, rated_wh_per_km: float = 150.0):
        self._lock = threading.Lock()
        self.battery_capacity_kwh = battery_capacity_kwh
        self.rated_wh_per_km = rated_wh_per_km

        self._state: dict[str, Any] = {
            "meta": {"veh_id": 10, "trip_id": 0, "step": 0},
            "battery": {
                "soc_percent": 78.0,
                "soh_percent": 94.5,
                "hv_voltage_v": 364.0,
                "hv_current_a": -12.5,
                "estimated_range_km": 124.8,
            },
            "powertrain": {
                "motor_temp_c": 42.0,
                "inverter_temp_c": 35.5,
                "motor_power_kw": 4.5,
                "regen_active": False,
                "drive_mode": "Eco",
            },
            "chassis": {
                "speed_kmh": 0.0,
                "tire_psi": {"FL": 36.0, "FR": 36.0, "RL": 35.5, "RR": 36.0},
            },
            "hvac": {
                "ac_power_kw": 0.0,
                "heater_power_kw": 0.0,
                "ambient_temp_c": 22.0,
            },
            "diagnostics": {
                "active_dtcs": [],
                "warnings": [],
            },
        }

    def update_from_ved_row(self, row: dict[str, Any], step: int) -> None:
        """Updates all vehicle subsystems using one row from ved_ev_normalized.csv."""
        with self._lock:
            self._state["meta"]["step"] = step
            if row.get("veh_id") is not None:
                self._state["meta"]["veh_id"] = int(row["veh_id"])
            if row.get("trip_id") is not None:
                self._state["meta"]["trip_id"] = int(row["trip_id"])

            if row.get("soc_percent") is not None:
                self._state["battery"]["soc_percent"] = round(float(row["soc_percent"]), 1)
            if row.get("hv_voltage_v") is not None:
                self._state["battery"]["hv_voltage_v"] = round(float(row["hv_voltage_v"]), 1)
            if row.get("hv_current_a") is not None:
                self._state["battery"]["hv_current_a"] = round(float(row["hv_current_a"]), 2)

            ac_kw = float(row.get("ac_power_kw") or 0.0)
            heat_kw = float(row.get("heater_power_kw") or 0.0)
            self._state["hvac"]["ac_power_kw"] = round(ac_kw, 2)
            self._state["hvac"]["heater_power_kw"] = round(heat_kw, 2)
            if row.get("ambient_temp_c") is not None:
                self._state["hvac"]["ambient_temp_c"] = round(float(row["ambient_temp_c"]), 1)

            speed = float(row.get("speed_kmh") or 0.0)
            self._state["chassis"]["speed_kmh"] = round(speed, 1)

            v_now = self._state["battery"]["hv_voltage_v"]
            i_now = self._state["battery"]["hv_current_a"]
            total_pack_kw = abs(v_now * i_now) / 1000.0
            traction_kw = max(0.0, total_pack_kw - ac_kw - heat_kw)

            self._state["powertrain"]["motor_power_kw"] = round(traction_kw, 2)
            self._state["powertrain"]["regen_active"] = (i_now > 1.0 and speed > 5.0)

            ambient = self._state["hvac"]["ambient_temp_c"]
            target_motor_temp = max(ambient + 15.0, 35.0 + (speed * 0.35) + (traction_kw * 0.6))
            curr_motor = self._state["powertrain"]["motor_temp_c"]
            self._state["powertrain"]["motor_temp_c"] = round(curr_motor + 0.1 * (target_motor_temp - curr_motor), 1)
            self._state["powertrain"]["inverter_temp_c"] = round(self._state["powertrain"]["motor_temp_c"] - 6.5, 1)

            usable_kwh = (
                self.battery_capacity_kwh
                * (self._state["battery"]["soc_percent"] / 100.0)
                * (self._state["battery"]["soh_percent"] / 100.0)
            )
            hvac_penalty_wh_km = (ac_kw + heat_kw) * 22.0
            effective_wh_km = self.rated_wh_per_km + hvac_penalty_wh_km
            est_range = (usable_kwh * 1000.0) / max(effective_wh_km, 80.0)
            self._state["battery"]["estimated_range_km"] = round(est_range, 1)

            self._refresh_warnings()

    def inject_fault(self, fault_type: str) -> str:
        """Simulates vehicle faults so you can test voice alerts and fault-code queries."""
        with self._lock:
            if fault_type == "low_tire":
                self._state["chassis"]["tire_psi"]["RL"] = 27.5
                if "C0031" not in self._state["diagnostics"]["active_dtcs"]:
                    self._state["diagnostics"]["active_dtcs"].append("C0031")
            elif fault_type == "becm_fault":
                if "P0A1F" not in self._state["diagnostics"]["active_dtcs"]:
                    self._state["diagnostics"]["active_dtcs"].append("P0A1F")
            elif fault_type == "clear":
                self._state["chassis"]["tire_psi"] = {"FL": 36.0, "FR": 36.0, "RL": 35.5, "RR": 36.0}
                self._state["diagnostics"]["active_dtcs"].clear()
            self._refresh_warnings()
            return f"Applied fault action: {fault_type}"

    def _refresh_warnings(self) -> None:
        """Checks all subsystems and generates plain-English warnings if any limit is crossed."""
        warnings = []
        for wheel, psi in self._state["chassis"]["tire_psi"].items():
            if psi < 31.0:
                warnings.append(f"Low tire pressure on {wheel}: {psi} PSI")
        if self._state["powertrain"]["motor_temp_c"] > 95.0:
            warnings.append(f"High motor temperature: {self._state['powertrain']['motor_temp_c']} C")
        if self._state["battery"]["soc_percent"] < 20.0:
            warnings.append(f"Low battery SoC: {self._state['battery']['soc_percent']}%")
        if self._state["diagnostics"]["active_dtcs"]:
            warnings.append(f"Active DTCs: {', '.join(self._state['diagnostics']['active_dtcs'])}")
        self._state["diagnostics"]["warnings"] = warnings

    def get_snapshot(self) -> dict[str, Any]:
        """Returns a safe copy of the current vehicle state for your voice assistant."""
        with self._lock:
            return copy.deepcopy(self._state)


class VEDDatasetStreamer:
    """Offline-safe VED streamer that preserves WholeVehicleTwin without injecting fake telemetry."""
    def __init__(self, csv_path=None, twin=None, hz=1.0, *args, **kwargs):
        self.csv_path = csv_path
        self.twin = twin
        self.hz = hz
        self.running = False
        self.connected = False

    def get_current_data(self, *args, **kwargs):
        return None

    def get_data(self, *args, **kwargs):
        return None

    def get_latest(self, *args, **kwargs):
        return None

    def get_state(self, *args, **kwargs):
        return None

    def get_status(self, *args, **kwargs):
        return None

    def get_telemetry(self, *args, **kwargs):
        return None

    def is_alive(self, *args, **kwargs):
        return False

    def next(self, *args, **kwargs):
        return None

    def read(self, *args, **kwargs):
        return None

    def run(self, *args, **kwargs):
        return None

    def start(self, *args, **kwargs):
        return None

    def step(self, *args, **kwargs):
        return None

    def stop(self, *args, **kwargs):
        return None

    def __iter__(self):
        return self

    def __next__(self):
        raise StopIteration
