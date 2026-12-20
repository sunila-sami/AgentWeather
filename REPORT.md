# AgentWeather: Final Report

**Author:** Sunila Sami
**Repository:** https://github.com/sunila-sami/AgentWeather
**Dashboard:** https://<your-app-name>.streamlit.app

## 1. Summary

AgentWeather forecasts six weather and air-quality metrics for Lahore, 24 hours ahead: AQI,
temperature, precipitation (mm and rain probability), humidity, UV index and wind (speed and
direction).

Data is collected every hour by GitHub Actions and stored in the Hopsworks Feature Store. Models are
trained daily and kept in the Hopsworks Model Registry. A LangGraph graph of four agents (Forecast,
Alert, Weather Report, Drift) produces the forecast, writes alerts and a news-style report, and
monitors drift. Every agent decision is logged, and a Streamlit dashboard shows the results.

## 2. Data sources

| Source | Used for | Notes |
|---|---|---|
| Open-Meteo | 24 months of hourly history, live weather, air quality, UV | Free, no key. Air quality comes from a model (CAMS), not a ground sensor. |
| OpenWeather | Live weather and PM2.5 / PM10, as extra columns | The free plan has no UV and no old hourly history. Its AQI is on a 1 to 5 scale. |
| AQICN | Live AQI from the Lahore Punjab University station | Current value only, no history. Used as a cross-check. |

**Fusion.** Open-Meteo is the backbone. OpenWeather and AQICN are kept as separate columns on the same
hourly timestamp (the "keep both as separate features" option). `aqi_fused` takes AQICN first and falls
back to Open-Meteo. A flag, `sources_disagree`, marks hours where AQICN and Open-Meteo differ by more
than 75 AQI points.

Models are trained on Open-Meteo only. OpenWeather and AQICN have no free hourly history, and adding
them to live data only would make live inputs different from the training inputs.

## 3. Imputation

The strategy is documented in `src/ingestion/impute.py` and has three layers:

1. Gaps of up to 3 hours: time interpolation.
2. Gaps of up to 6 hours: forward-fill.
3. Anything still empty: the median of the same hour of the day, then the column median.

Missing rain values are filled with 0, because a missing rain reading is treated as no rain.
In the data used for training, no values were missing.

## 4. Features and targets

- **Time features:** hour, day, month, day of week. `month` and `day` are dropped for modelling,
  because a season does not repeat inside the training window and the models used them to memorise it.
- **Derived features:** 1-hour change, 3-hour and 24-hour rolling mean, 24-hour lag, and wind direction
  as sine and cosine (so 359 and 1 degree are close).
- **Targets:** each metric shifted 24 hours ahead. The newest 24 hours have no target and are used for
  forecasting only. Rain probability is a 0/1 label (rain above 0.1 mm), modelled with a classifier.
  Wind direction is predicted as sine and cosine and converted back to degrees.
- **Size and split:** about 17,250 training rows (24 months), split by time: 80% train (13,804 rows),
  20% validation (3,452 rows).

## 5. Models and results

Three model families were trained and compared with a naive baseline (the value from 24 hours ago),
using RMSE, MAE and R2 on a time-based split.

| Family | Models |
|---|---|
| Statistical | SARIMAX (24-hour seasonal part) |
| Classical ML | Ridge, Random Forest (they predict the change from the current value) |
| Deep learning | LSTM, PyTorch, 24-hour input window |

### Validation RMSE, 24 months of data (lower is better)

| Metric | Naive | Ridge | Random Forest | LSTM | Best |
|---|---|---|---|---|---|
| AQI | 27.70 | **23.60** | 25.04 | 26.73 | Ridge |
| Temperature (C) | 1.447 | **1.397** | 1.435 | 1.893 | Ridge |
| Rain (mm) | 0.897 | 0.668 | **0.660** | 0.764 | Random Forest |
| Humidity (%) | 7.34 | 7.00 | **6.95** | 9.03 | Random Forest |
| UV index | 0.528 | **0.444** | 0.524 | 0.601 | Ridge |
| Wind speed (km/h) | 3.27 | **2.62** | 2.70 | 3.21 | Ridge |
| Wind direction, sin | 0.815 | **0.655** | 0.659 | 0.735 | Ridge |
| Wind direction, cos | 0.714 | 0.564 | **0.562** | 0.592 | Random Forest |

Rain probability (classifier): the naive baseline has an AUC of 0.616 and the Random Forest has 0.787.

SARIMAX was scored per day (24 hours ahead from each day), so it is not directly comparable with the
table above. Against its own naive baseline: AQI RMSE 20.5 against 28.0, humidity 6.67 against 7.37,
temperature 1.38 against 1.46.

### Production models

The final training script (`train_final.py`) reads the training table from the Hopsworks Feature Store,
picks the better of Ridge and Random Forest for each target, and stores the result in the Model Registry.
Scores moved slightly when training switched to the Feature Store table.

| Target | Model | Validation RMSE |
|---|---|---|
| AQI | Ridge | 23.47 |
| Temperature | Ridge | 1.376 |
| Rain (mm) | Random Forest | 0.527 |
| Humidity | Random Forest | 6.87 |
| UV | Ridge | 0.429 |
| Wind speed | Ridge | 2.61 |
| Wind sin | Ridge | 0.656 |
| Wind cos | Random Forest | 0.559 |
| Rain probability | Random Forest classifier | 0.241 |

### Findings

- With 6 months of data the naive baseline beat the models on most metrics, because the validation
  period (winter) was very different from training (summer and monsoon). With 24 months the models beat
  it on every target.
- Temperature and UV gain little over naive, because the daily cycle is already strong.
- The LSTM learned well (training loss fell from 0.82 to 0.27) but lost to Ridge and Random Forest on
  validation. With about two years of hourly data, the simpler models were more reliable.
- Rain in millimetres stays hard to predict (R2 close to 0), because rain is rare and sudden.

### Replace-only-if-better rule

`train_final.py` scores the saved model again on the same validation data, and replaces it only if the
new model is better. Running it twice on the same data kept every old model
(for example `kept old model (old 23.600 <= new 23.600)`).

### Explainability

SHAP was run on all nine production models (`dashboard/assets/shap`). AQI depends most on current PM2.5
and the 24-hour AQI average, temperature on the current and previous-day temperature, and rain on
recent rain. These match how the weather behaves.

## 6. Agents

One LangGraph graph with four nodes sharing one state: Forecast, Alert, Weather Report, Drift.

| Agent | What it does |
|---|---|
| Forecast | Downloads the models from the Model Registry, forecasts the next 24 hours, writes the Forecast Ledger |
| Alert | Fixed rules check all six metrics (for example AQI 150, 200 and 300; heat 38 and 45 C; UV 8 and 11; rain 7.5 mm/h or a 70% chance; wind 40 and 60 km/h). The LLM writes advice for the general public, sensitive groups and outdoor workers. A fixed template is the fallback. |
| Weather Report | Writes a news-style report from the forecast and alerts, with a template fallback. It runs every hour, which covers the daily and after-a-new-alert requirement. |
| Drift | Data drift: PSI of the last 10 days against the same month in earlier years, threshold 0.25. Model drift: recent error divided by validation error, threshold 1.5. It can start the daily training workflow, at most once every 24 hours. |

LLM: Groq, `openai/gpt-oss-20b` first and `openai/gpt-oss-120b` as the second try, then the template.

Logs stored in the Feature Store: forecast ledger (time, metric, forecast), agent call log (prompt,
response, latency, status; failed calls form the failure log), drift log (time, metric, drift type,
score, threshold, action) and agent decisions.

## 7. Automation

| Workflow | When | What |
|---|---|---|
| `hourly_ingest.yml` | Every hour | Ingest and upload features, download models, run the agents, export dashboard data |
| `daily_train.yml` | Every day, and when the Drift Agent asks | Download current models, train, register only the models that improved |

## 8. Issues and fixes

| Issue | Fix |
|---|---|
| Hopsworks upload timed out (Kafka and HDFS errors) from a Windows PC | Used the HUDI format, then ran the uploads on GitHub Actions (Linux) |
| `delta library is not installed` | Installed `deltalake`, then switched to HUDI |
| Naive baseline beat the models on 6 months of data | Extended history to 24 months, dropped `month` and `day`, and made models predict the change |
| Rain-probability AUC looked too good (0.93) on 6 months | The validation window had almost no rain. On 24 months it is 0.79, which is more honest |
| AQICN Lahore US Embassy reading was 22 months old | Added a freshness check (6 hours) and switched to the Punjab University station |
| AQICN 308, Open-Meteo 149 and OpenWeather PM2.5 87 for the same hour | AQICN is a cross-check only, a disagreement flag was added, and models stay on Open-Meteo |
| Groq returned 404 for retired models | Listed the available models, switched to gpt-oss, and the log now stores the real error |
| The LLM described a 9 to 17 C day as warm | Added temperature guidance to the prompt |
| Drift flagged every feature (season change) | Compare with the same month of earlier years |
| Open-Meteo read timeouts on the GitHub runner | Retries with growing waits and a 60-second timeout |
| Saved models failed to load on the runner (scikit-learn version) | Pinned library versions and Python 3.13 |
| Models missing on the runner | Added a download step from the Model Registry before the agents |
| Wrong GitHub secrets (invalid key, empty project name) | Entered the secrets again |

## 9. Agent performance

The numbers below come from the dashboard tab "Drift and Failures" and from
`dashboard/live/agent_calls.csv`, `drift_log.csv` and `agent_decisions.csv`.

### LLM calls

- Calls logged: `<N>`
- Failed calls: `<N>` (`<N>`%)
- Average latency: `<N>` s
- The first failures were HTTP 404 errors on two retired Llama models. After switching models, the
  alert and report were written by the LLM.
- When the LLM failed, the template text was served and the run did not stop. This was tested by
  running with a model that returned 404.

### Alert quality

- On the day tested, the rules raised AQI "Very Unhealthy" (peak about 238). This is consistent with the
  high AQICN reading and with OpenWeather PM2.5.
- Alerts raised in the logged period: `<N>`. Judged useful: `<N>`.
- Problems found and fixed: a humidity alert at 95% in winter fog (threshold raised to 98%), and an LLM
  sentence that called a cold day warm (prompt corrected).

### Drift detection

- The first version flagged 6 of 6 features, because it compared December with all 24 months. After
  comparing with the same month of earlier years, 4 of 6 stayed flagged: AQI (PSI 3.1), PM2.5 (1.6),
  temperature (0.41) and wind speed (0.38). AQI and PM2.5 are far above the 0.25 threshold, which points
  to a real difference from earlier Decembers. Temperature and wind are only just above it.
- Model drift on humidity was 1.53 against a threshold of 1.5.
- Drift events logged: `<N>`. Retraining requested: `<N>`.

## 10. Limits and future work

- Open-Meteo AQI comes from a model and can differ from ground sensors.
- AQICN has no free history, so it cannot be a training input yet. After a few weeks of live data it can
  be added as a feature.
- Forecasts are checked against reality only through the drift agent. A daily table of forecast against
  actual values would show accuracy more clearly.
- Hourly report writing uses more LLM calls than needed. It could run once a day and after a new alert.