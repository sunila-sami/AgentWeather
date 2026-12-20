import pandas as pd
from langgraph.graph import END, StateGraph
from typing import TypedDict

from alert_agent import run_alerts
from drift_agent import run_drift
from forecast_agent import run_forecast
from report_agent import run_report


class State(TypedDict, total=False):
    forecast: list
    alerts: list
    alert_text: str
    alert_source: str
    report: str
    report_source: str
    drift_events: list
    drift_action: str


def forecast_node(state):
    f = run_forecast()
    f["forecast_time"] = f["forecast_time"].astype(str)
    return {"forecast": f.to_dict("records")}


def alert_node(state):
    alerts, text, source = run_alerts(pd.DataFrame(state["forecast"]))
    return {"alerts": alerts, "alert_text": text, "alert_source": source}


def report_node(state):
    text, source = run_report(pd.DataFrame(state["forecast"]), state["alerts"])
    return {"report": text, "report_source": source}


def drift_node(state):
    events, checked, action = run_drift()
    return {"drift_events": events, "drift_action": action}


builder = StateGraph(State)
builder.add_node("forecast", forecast_node)
builder.add_node("alert", alert_node)
builder.add_node("report", report_node)
builder.add_node("drift", drift_node)
builder.set_entry_point("forecast")
builder.add_edge("forecast", "alert")
builder.add_edge("alert", "report")
builder.add_edge("report", "drift")
builder.add_edge("drift", END)
graph = builder.compile()

if __name__ == "__main__":
    result = graph.invoke({})
    import json
    os_makedirs = __import__("os").makedirs
    os_makedirs("data", exist_ok=True)
    keys = ["forecast", "alerts", "alert_text", "alert_source",
            "report", "report_source", "drift_events", "drift_action"]
    with open("data/latest_run.json", "w", encoding="utf-8") as fh:
        json.dump({"generated_at": pd.Timestamp.now(tz="Asia/Karachi").isoformat(),
                   **{k: result.get(k) for k in keys}}, fh, default=str)
    print("\n=== ALERTS (" + result["alert_source"] + ") ===")
    print(result["alert_text"])
    print("\n=== REPORT (" + result["report_source"] + ") ===")
    print(result["report"])
    print("\n=== DRIFT ===")
    for e in result["drift_events"]:
        print(e)
    print("Action:", result["drift_action"])
    try:
        from logs_store import sync_logs
        sync_logs()
    except Exception as e:
        print("Log sync failed:", str(e)[:200])