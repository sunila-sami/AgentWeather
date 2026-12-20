# AgentWeather: Lahore weather and air-quality forecasting

AgentWeather forecasts six weather and air-quality metrics for Lahore, 24 hours ahead:
**AQI, temperature, precipitation (mm and rain probability), humidity, UV index and wind
(speed and direction)**.

The system runs by itself on a serverless stack. GitHub Actions collects data every hour,
Hopsworks stores the features and models, and a team of four LangGraph agents writes the
forecast, the alerts and a news-style weather report, and watches for data and model drift.
Every agent decision is logged.

**Live dashboard:** https://agentweather-sunila.streamlit.app/

**Report:** [REPORT.md](REPORT.md)

Built by Sunila Sami.

## How it works

```
Open-Meteo, OpenWeather, AQICN
        |
        v
Feature pipeline (hourly): fetch, fuse, impute, features
        |
        v
Hopsworks Feature Store  <---->  Training (daily, and when drift is found)
        |                                   |
        |                                   v
        |                        Hopsworks Model Registry
        v                                   |
LangGraph agents: Forecast -> Alert -> Report -> Drift
        |
        v
Logs in the Feature Store  +  Streamlit dashboard
```

1. **Collect.** Weather and air quality for Lahore are fetched every hour.
2. **Prepare.** Sources are joined on the hour, gaps are filled, and features are built.
3. **Store.** Raw data and features go to the Hopsworks Feature Store.
4. **Train.** Models are trained daily on 24 months of history with targets shifted 24 hours ahead.
   A new model replaces the registered one only if it scores better on validation.
5. **Forecast.** The agents load the models from the Model Registry and forecast the next 24 hours.
6. **Show.** The dashboard displays forecasts, the report, alerts, EDA, SHAP and drift.

## Data sources

| Source | Used for |
|---|---|
| Open-Meteo | 24 months of hourly history, live weather, air quality and UV (training data) |
| OpenWeather | Live weather and PM2.5 / PM10, kept as extra columns |
| AQICN | Live AQI from the Lahore Punjab University station, used as a cross-check |

AQICN readings older than 6 hours are rejected. Open-Meteo is the backbone for training because
the other two sources have no free hourly history.

## Imputation

Missing values are filled in three layers, documented in `src/ingestion/impute.py`:

1. Gaps up to 3 hours: time interpolation
2. Gaps up to 6 hours: forward-fill
3. Anything left: median of the same hour of the day, then the column median

Missing rain values are filled with 0.

## Models

Every model is compared with a naive baseline (the value from 24 hours ago) on a time-based split,
using RMSE, MAE and R2.

| Family | Models |
|---|---|
| Statistical | SARIMAX |
| Classical ML | Ridge, Random Forest (used in production) |
| Deep learning | LSTM (PyTorch) |

Ridge and Random Forest predict the change from the current value. Rain probability uses a
Random Forest classifier. SHAP explains the production models. See [REPORT.md](REPORT.md) for scores.

## Agents

All four agents are nodes of one LangGraph graph (`src/agents/graph.py`).

| Agent | What it does |
|---|---|
| Forecast | Loads the best models, produces the 24-hour forecast, writes the Forecast Ledger |
| Alert | Fixed rules check all six metrics for hazards. An LLM (Groq) writes advice for the general public, sensitive groups and outdoor workers. A template is the fallback |
| Weather Report | Writes a news-style report from the forecast and alerts, with a template fallback |
| Drift | Data drift (PSI against the same month in earlier years) and model drift (recent error against validation error). Can start an extra training run |

Logs stored in the Feature Store: forecast ledger, agent call log (prompt, response, latency, status,
failed calls), drift log and agent decisions.

## Automation (GitHub Actions)

| Workflow | When | What |
|---|---|---|
| `hourly_ingest.yml` | Every hour | Ingest and upload features, download models, run the agents, export dashboard data |
| `daily_train.yml` | Every day, and when the Drift Agent asks | Train, compare with the registered models, register only the ones that improved |
| `backfill_upload.yml` | By hand | Load 24 months of history and targets into the Feature Store |

## Project structure

```
.github/workflows/    GitHub Actions workflows
src/ingestion/        fetch, fuse, impute, features, backfill, upload
src/training/         training, SARIMAX, LSTM, SHAP, Model Registry upload
src/agents/           LangGraph agents, LLM helper, logs, model download
notebooks/            EDA notebook
dashboard/            Streamlit app, EDA and SHAP charts, live data
```

## Run it yourself

Requires Python 3.13 (the version the models were trained with).

```
pip install -r requirements.txt
python src/ingestion/backfill.py
python src/training/train_final.py
python src/agents/graph.py
streamlit run dashboard/app.py
```

Create a `.env` file (never commit it) with:

```
HOPSWORKS_API_KEY=...
HOPSWORKS_PROJECT=...
OPENWEATHER_API_KEY=...
AQICN_TOKEN=...
GROQ_API_KEY=...
```

For GitHub Actions, add the same five values as repository secrets
(Settings, Secrets and variables, Actions).

## Limits

- Open-Meteo AQI is modelled (CAMS) and can differ from ground sensors.
- AQICN has no free history, so it is a cross-check and not a training input.
- Forecasts are model estimates and not official warnings.
