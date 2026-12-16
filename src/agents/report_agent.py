import os

import numpy as np

from llm import ask_llm
from logs import log_decision


def compass(deg):
    names = ["north", "north-east", "east", "south-east",
             "south", "south-west", "west", "north-west"]
    return names[int((deg + 22.5) // 45) % 8]


def summarize(f):
    # Turn the 24h forecast table into a few plain facts
    rad = np.radians(f["wind_direction_deg"])
    mean_dir = np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360
    return {
        "aqi_peak": round(float(f["aqi"].max())),
        "aqi_avg": round(float(f["aqi"].mean())),
        "temp_min": round(float(f["temperature_c"].min()), 1),
        "temp_max": round(float(f["temperature_c"].max()), 1),
        "rain_prob_max": round(float(f["rain_probability"].max()) * 100),
        "rain_mm_total": round(float(f["precipitation_mm"].sum()), 1),
        "humidity_avg": round(float(f["humidity_pct"].mean())),
        "uv_max": round(float(f["uv_index"].max()), 1),
        "wind_max": round(float(f["wind_speed_kmh"].max())),
        "wind_from": compass(mean_dir),
    }


def template_report(s, alerts):
    # Fallback: fixed text, used when the LLM fails
    text = (f"Lahore weather report. Temperatures will range from {s['temp_min']} to "
            f"{s['temp_max']} C over the next 24 hours, with humidity around {s['humidity_avg']}%. "
            f"Air quality is expected to peak at an AQI of {s['aqi_peak']} (average {s['aqi_avg']}). "
            f"The chance of rain is up to {s['rain_prob_max']}% with about {s['rain_mm_total']} mm in total. "
            f"The UV index will reach {s['uv_max']}. Winds blow from the {s['wind_from']} "
            f"at up to {s['wind_max']} km/h.")
    if alerts:
        text += " Active alerts: " + ", ".join(f"{a['metric']} ({a['level']})" for a in alerts) + "."
    return text


def run_report(f, alerts):
    s = summarize(f)
    fallback = template_report(s, alerts)
    alert_line = ", ".join(f"{a['metric']}: {a['level']}" for a in alerts) or "none"
    prompt = ("Write a short news-style weather report (110 to 150 words) for Lahore, Pakistan, "
              "like a TV presenter. Use only these facts and do not invent numbers. "
              "Describe temperature honestly: below 15 C is cold, 15 to 25 C is mild, "
              "above 35 C is hot. Do not call the weather hot, muggy or warm unless the facts say so.\n"
              f"Facts for the next 24 hours: {s}\nActive alerts: {alert_line}")
    text, source = ask_llm("report", prompt, fallback, max_tokens=400)

    os.makedirs("data/reports", exist_ok=True)
    with open("data/reports/latest.md", "w", encoding="utf-8") as fh:
        fh.write(text)
    log_decision("report", "report written", f"written by {source}, {len(alerts)} alert(s)")
    return text, source