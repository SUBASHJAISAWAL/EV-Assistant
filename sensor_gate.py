import glob
import os
import re

WORD_TO_DIGIT = {
    "zero": "0", "oh": "0", "o": "0",
    "one": "1", "two": "2", "to": "2", "too": "2",
    "three": "3", "four": "4", "for": "4",
    "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9",
}

LIVE_TELEMETRY_PHRASES = (
    "driving range", "range left", "remaining range", "how much range",
    "battery percentage", "battery percent", "battery level", "battery health",
    "state of charge", "soc", "soh", "charge level",
    "tire pressure", "tyre pressure", "psi",
    "fault code", "fault codes", "error code", "error codes", "dtc",
    "vehicle status", "car status", "entire vehicle", "check vehicle",
    "check my car", "check the car", "live data", "real time data",
    "real-time data", "telemetry", "sensor data", "sensors",
)

CONTEXT_NOUNS = ("battery", "range", "tire", "tyre", "charge", "voltage", "temperature", "temp")
STATUS_MODIFIERS = ("my", "current", "currently", "left", "remaining", "now", "check", "status", "level", "health")

# General advice/how-to words that should ALWAYS reach the manual RAG & LLM
ADVICE_PREFIXES = (
    "how", "why", "tips", "ways", "improve", "increase",
    "maximize", "extend", "what is the recommended", "recommended",
)

REPORTED_STATUS_KEYWORDS = (
    "dashboard", "cluster", "screen", "warning", "indicator", "light",
    "blinking", "flashing", "message", "alert", "shows", "showing", "shown",
    "says", "saying", "display", "displayed", "won't charge", "not charging",
    "overheating", "hot", "low pressure", "flat", "limp mode", "turtle",
    "reduced power", "won't start", "dead", "stuck", "noise", "vibration",
)

FALLBACK_PROMPT = (
    "Live car sensors are not connected. Tell me your battery percent or warning code, "
    "or ask a general E V question."
)


def is_live_obd_connected() -> bool:
    if os.environ.get("OBD_LIVE", "").strip() == "1":
        return True
    if glob.glob("/dev/rfcomm*") or glob.glob("/dev/ttyUSB*"):
        return True
    can_state = "/sys/class/net/can0/operstate"
    if os.path.exists(can_state):
        try:
            with open(can_state, "r", encoding="utf-8") as f:
                if f.read().strip().lower() == "up":
                    return True
        except OSError:
            pass
    return False


def normalize_spoken_dtc(text: str) -> list[str]:
    raw_tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    mapped = [WORD_TO_DIGIT.get(tok, tok) for tok in raw_tokens]
    collapsed, buf = [], ""
    for tok in mapped:
        if len(tok) == 1 and tok.isalnum():
            buf += tok
        else:
            if buf:
                collapsed.append(buf)
                buf = ""
            collapsed.append(tok)
    if buf:
        collapsed.append(buf)
    matches = re.findall(r"\b([pbcu][0-3][0-9a-f]{3})\b", " ".join(collapsed))
    seen = []
    for code in matches:
        up = code.upper()
        if up not in seen:
            seen.append(up)
    return seen


def _has_reported_reading(lower_text: str) -> bool:
    return bool(
        re.search(
            r"\b\d+(?:\.\d+)?\s*(?:%|percent|psi|bar|volts?|amps?|degrees?|km|kilometers?)\b",
            lower_text,
        )
    )


def _asks_for_live_telemetry(lower_text: str) -> bool:
    # Never block general "how-to" or range-improvement questions
    if any(w in lower_text for w in ADVICE_PREFIXES):
        return False
    if any(phrase in lower_text for phrase in LIVE_TELEMETRY_PHRASES):
        return True
    words = set(re.findall(r"[a-z0-9]+", lower_text))
    return any(n in words for n in CONTEXT_NOUNS) and any(m in words for m in STATUS_MODIFIERS)


def evaluate_query(user_text: str) -> tuple[str, str]:
    if is_live_obd_connected():
        return ("passthrough", user_text)

    lower = user_text.lower()
    dtcs = normalize_spoken_dtc(user_text)
    has_report = (
        bool(dtcs)
        or _has_reported_reading(lower)
        or any(k in lower for k in REPORTED_STATUS_KEYWORDS)
    )

    if has_report:
        clean_query = f"{user_text} (DTC {', '.join(dtcs)})" if dtcs else user_text
        return ("diagnose", clean_query)

    if _asks_for_live_telemetry(lower):
        return ("fallback", FALLBACK_PROMPT)

    return ("passthrough", user_text)