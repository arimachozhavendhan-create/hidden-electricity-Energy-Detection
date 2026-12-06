# ⚡ ENERGY DETECTIVE – DISCOVER HIDDEN ELECTRICITY WASTE

An AI-powered household electricity monitoring web application built with **Python 3**, **Streamlit**, **Pandas**, **NumPy**, **Scikit-learn**, **Plotly**, and **Matplotlib**. It analyzes 15-minute smart-meter electricity consumption, detects five common categories of hidden electricity waste, estimates wasted energy (kWh) and cost in **Indian Rupees (₹)**, and delivers prioritized energy-saving recommendations.

---

## Key Capabilities

1. **Realistic Simulated Smart-Meter Dataset (90 Days / 8,640 Readings)**
   - 15-minute interval readings (`timestamp`, `load_kw`, `outdoor_temp_c`, `occupancy`, `waste_label`).
   - Chronological split: first **60 days (5,760 rows)** for training and last **30 days (2,880 rows)** for testing.
   - Clearly labeled in the UI as **simulated data**, distinct from user-uploaded smart-meter CSVs.

2. **Five Detected Electricity-Waste Categories**
   - **AC Left ON (Unoccupied)** — AC left running while nobody is at home.
   - **Standby / Phantom Load** — Overnight or idle electronic phantom draw.
   - **Refrigerator Fault** — Unusually high or continuous compressor cycling.
   - **Water Pump Left Running** — Overhead tank pump running past normal fill duration.
   - **Lights Left ON (Unoccupied)** — Lighting load active when household is empty.

3. **AI & Machine Learning Pipeline**
   - **Expected-Load Profiler:** Baseline learned per 15-minute slot of day, weekday/weekend, and occupancy.
   - **EWMA & Upper CUSUM:** Statistical control charts tracking slow increases in night-time (`00:00–05:45`) base load.
   - **Rule-Based Detector:** Explainable excess-load & context rules.
   - **Isolation Forest:** Unsupervised anomaly scoring.
   - **Random Forest Classifier:** Multi-class waste classification evaluated with Precision, Recall, F1-score, Confusion Matrix, and Feature Importances.
   - **K-Means Clustering (`k=4`):** Uncovers four distinct daily 24-hour household load archetypes.

4. **Interactive Dashboard & CSV Support**
   - Six full-featured sections: **Home Dashboard**, **Electricity Monitoring**, **AI Waste Detection**, **Money & Energy Analysis**, **Recommendations**, and **Machine Learning Results**.
   - Upload custom CSV files with schema validation and helpful error/warning messages.
   - Filter by analysis window, date range, waste category, severity, detection engine, and electricity tariff (`₹/kWh`).
   - Download filtered waste event reports as CSV.

---

## Project Structure

```text
energy-detective/
├── app.py                     # Main Streamlit application & UI
├── data_generator.py          # 90-day (8,640-row) simulated smart-meter data generator
├── preprocessing.py           # CSV upload validation, cleaning, chronological split
├── feature_engineering.py     # Expected-load profile, rolling features, EWMA & CUSUM
├── detection_models.py        # Rule-based, Isolation Forest, Random Forest, K-means (k=4)
├── energy_calculator.py       # Dynamic kWh, ₹ cost, savings %, daily/weekly aggregations
├── visualizations.py          # Plotly & Matplotlib charts
├── recommendations.py         # Practical, savings-ranked household recommendations
├── requirements.txt           # Python package dependencies
├── README.md                  # Setup and usage documentation
└── data/
    └── sample_energy_data.csv # Generated 90-day simulated dataset
```

---

## Setup & Running Instructions

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. (Optional) Regenerate the Simulated Sample Dataset

```bash
python data_generator.py
```

### 4. Launch the Application

```bash
streamlit run app.py
```

The dashboard will open automatically in your browser at `http://localhost:8501`.

## Deploying a Shareable Dashboard

You can host this app on [Streamlit Community Cloud](https://share.streamlit.io/):

1. Push this project folder to a GitHub repository.
2. In Streamlit Community Cloud, select **Create app** and connect that repository.
3. Choose the deployment branch and set the app file to `app.py`.
4. Deploy. Streamlit installs the packages listed in `requirements.txt` and provides a shareable URL.

The free service may put an app to sleep after inactivity, so it is not guaranteed to stay continuously active. Uploaded meter data is processed by the hosted app; avoid uploading data you do not want handled by that service.

---

## Custom CSV Upload Format

To analyze your own household smart-meter CSV, include:
- **Required:** `timestamp` (ISO datetime, e.g. `2026-01-01 00:15:00`) and `load_kw` (numeric kW).
- **Optional:** `outdoor_temp_c` (°C), `occupancy` (`1`/`0`), and `waste_label` (for accuracy evaluation).
