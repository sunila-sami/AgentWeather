from llm import ask_llm
from logs import log_decision

ADVICE = {
    "AQI": ("Limit time outdoors and wear an N95 mask if you must go out.",
            "Children, elderly and people with asthma or heart disease should stay indoors.",
            "Wear a mask, take breaks indoors, and avoid heavy physical work."),
    "Temperature": ("Drink water and avoid going out in extreme temperatures.",
                    "Elderly, children and sick people should stay in a safe temperature.",
                    "Take regular breaks in shade or indoors and stay hydrated."),
    "Rain": ("Expect wet roads, so allow extra travel time.",
             "Avoid flooded areas and low roads.",
             "Protect equipment and avoid working near water or electricity."),
    "Humidity": ("Expect damp or very dry air and low visibility in the morning.",
                 "People with breathing problems should take care.",
                 "Take care on the road in low visibility."),
    "UV": ("Use sunscreen and a hat around midday.",
           "Keep children and people with sensitive skin in the shade.",
           "Cover up and rest in shade during midday."),
    "Wind": ("Secure loose objects and drive carefully.",
             "Stay indoors if dust is blowing.",
             "Avoid working at heights and near unsecured structures."),
}


def check_rules(f):
    # Fixed rules over the next 24 hours. Returns a list of hazards.
    alerts = []

    def add(metric, level, value, unit):
        alerts.append({"metric": metric, "level": level, "value": round(float(value), 1), "unit": unit})

    aqi = f["aqi"].max()
    if aqi >= 300:
        add("AQI", "Hazardous", aqi, "")
    elif aqi >= 200:
        add("AQI", "Very Unhealthy", aqi, "")
    elif aqi >= 150:
        add("AQI", "Unhealthy", aqi, "")

    hot, cold = f["temperature_c"].max(), f["temperature_c"].min()
    if hot >= 45:
        add("Temperature", "Extreme heat", hot, "C")
    elif hot >= 38:
        add("Temperature", "Heat", hot, "C")
    if cold <= 3:
        add("Temperature", "Cold", cold, "C")

    if f["precipitation_mm"].max() >= 7.5:
        add("Rain", "Heavy rain", f["precipitation_mm"].max(), "mm/h")
    elif f["rain_probability"].max() >= 0.7:
        add("Rain", "Rain likely", f["rain_probability"].max() * 100, "%")

    if f["humidity_pct"].max() >= 98:
        add("Humidity", "Very high humidity", f["humidity_pct"].max(), "%")
    if f["humidity_pct"].min() <= 15:
        add("Humidity", "Very dry air", f["humidity_pct"].min(), "%")

    uv = f["uv_index"].max()
    if uv >= 11:
        add("UV", "Extreme UV", uv, "")
    elif uv >= 8:
        add("UV", "Very high UV", uv, "")

    wind = f["wind_speed_kmh"].max()
    if wind >= 60:
        add("Wind", "Severe wind", wind, "km/h")
    elif wind >= 40:
        add("Wind", "Strong wind", wind, "km/h")
    return alerts


def template_text(alerts):
    # Fallback: simple fixed text, used when the LLM fails
    lines = []
    for a in alerts:
        pub, sens, work = ADVICE[a["metric"]]
        lines.append(f"{a['metric']} - {a['level']} (peak {a['value']} {a['unit']})\n"
                     f"  General public: {pub}\n  Sensitive groups: {sens}\n  Outdoor workers: {work}")
    return "\n".join(lines)


def run_alerts(f):
    alerts = check_rules(f)
    if not alerts:
        log_decision("alert", "no alert", "no rule was triggered in the next 24 hours")
        return alerts, "No weather or air-quality hazards are expected in the next 24 hours.", "none"

    fallback = template_text(alerts)
    hazards = "; ".join(f"{a['metric']}: {a['level']} (peak {a['value']} {a['unit']})" for a in alerts)
    prompt = ("You write public weather alerts for Lahore, Pakistan. Hazards in the next 24 hours: "
              f"{hazards}. For each hazard write 3 short lines headed 'General public:', "
              "'Sensitive groups:' and 'Outdoor workers:'. Use simple words. Do not invent numbers.")
    text, source = ask_llm("alert", prompt, fallback)
    log_decision("alert", f"{len(alerts)} alert(s) triggered",
                 f"{hazards}; text written by {source}")
    return alerts, text, source