# Department Sleep-Wake Rhythm Anomaly Detection System

Extracts 24-hour activity rhythms from HIS operation logs, detects rhythm shifts and nighttime abnormal activity, and generates explainable rhythm anomaly reports to help medical affairs departments, quality control departments, and IT departments identify management issues and data fabrication signs.

## Features

- **Rhythm Fingerprint Analysis**: Extracts each department's 24-hour main activity cycle using FFT, generating visualized rhythm fingerprints
- **Rhythm Shift Detection**: Compares with historical baselines to detect abnormal peak time shifts (threshold: 2 hours)
- **Nighttime Abnormal Activity Detection**: Identifies departments with abnormally increased nighttime (22:00-06:00) activity ratios
- **Monthly Trend Tracking**: Compares rhythm changes between adjacent months to discover gradual anomalies
- **Department Type Stratification**: Establishes baselines separately for internal medicine, surgery, ICU, emergency, and outpatient departments
- **Data Quality Report**: Checks log coverage and identifies departments with incomplete data
- **HTML Visualization Dashboard**: Generates standalone HTML reports with inline CSS/JS
- **LLM Narrative Report**: Auto-generates natural language reports for department anomaly analysis (optional)

## Input Data Format

```csv
科室代码,操作类型,操作时间
DEPT001,登录,2024-01-15 08:23:15
DEPT001,开医嘱,2024-01-15 08:25:32
DEPT002,病历书写,2024-01-15 09:12:00
```

Supported input formats: CSV, JSON, Excel

## Usage

### Python Environment Setup

```bash
cd department-rhythm-detector
pip install -r requirements.txt
```

### CLI Usage

```bash
# Full analysis (generates HTML + LLM report)
node cli.js --input data/sample_his_log.csv --output report.html

# Disable LLM report
node cli.js --input data/sample_his_log.csv --no-llm --output report.html

# Specify baseline months
node cli.js --input data/sample_his_log.csv --baseline 6 --output report.html

# Output JSON format
node cli.js --input data/sample_his_log.csv --format json --output result.json
```

### Python API Usage

```python
from src.data_loader import DataLoader
from src.rhythm_analyzer import RhythmAnalyzer
from src.anomaly_detector import AnomalyDetector
from src.visualizer import Visualizer

# Load data
loader = DataLoader()
df = loader.load("data/sample_his_log.csv")

# Extract rhythm
analyzer = RhythmAnalyzer()
rhythm_matrix = analyzer.aggregate(df)

# Detect anomalies
detector = AnomalyDetector()
anomalies = detector.detect(rhythm_matrix)

# Generate report
viz = Visualizer()
viz.generate_html(anomalies, "report.html")
```

## Tech Stack

- **Data Analysis**: pandas, numpy, scipy, scikit-learn
- **Visualization**: matplotlib, seaborn, ECharts
- **CLI**: Node.js, TypeScript, commander, ora, chalk
- **Report Generation**: Jinja2, OpenAI API (optional)
- **Data Validation**: pydantic

## Project Structure

```
department-rhythm-detector/
├── .gitignore
├── README.md
├── buymeacoffee.png
├── requirements.txt
├── package.json
├── config.py
├── cli.js
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── rhythm_analyzer.py
│   ├── anomaly_detector.py
│   ├── report_generator.py
│   └── visualizer.py
├── data/
│   └── sample_his_log.csv
└── templates/
```

## Configuration

Department type mapping can be configured in `config.py`:

```python
DEPT_TYPES = {
    "内科系": ["DEPT001", "DEPT002"],
    "外科系": ["DEPT003", "DEPT004"],
    "ICU": ["DEPT005"],
    "急诊": ["DEPT006"],
    "门诊": ["DEPT007"]
}
```

## Department Type Descriptions

| Type | Description | Normal Work Pattern |
|------|-------------|---------------------|
| Internal Medicine | General internal medicine | Day shifts primarily |
| Surgery | Surgery, operating room | Active during surgery hours |
| ICU | Intensive Care Unit | 24-hour rotation |
| Emergency | Emergency department | Night shifts primarily |
| Outpatient | Outpatient departments | Active during daytime |

## Anomaly Detection Criteria

- **Rhythm Shift**: Current month peak time vs historical baseline shift > 2 hours
- **Nighttime Anomaly**: Nighttime activity ratio > historical mean + 2σ
- **Intensity Sudden Change**: Current month vs previous month amplitude change > 30%

## Output Report Interpretation Guide

### HTML Report Structure

The generated HTML report contains the following modules:

1. **Report Header**
   - Title, data time range, generation time
   - Data quality summary (department coverage statistics)

2. **Department 24-Hour Fingerprint (Polar Chart)**
   - Polar chart showing department's full-day activity distribution
   - Larger outer ring indicates denser activity during that period
   - Multiple departments can be overlaid for comparison (different colors)

3. **Nighttime Activity Ratio Bar Chart**
   - X-axis: Department code
   - Y-axis: Nighttime (22:00-06:00) activity ratio (%)
   - Red marking for abnormal departments exceeding baseline + 2σ

4. **Monthly Change Heatmap**
   - Horizontal: Departments
   - Vertical: Months
   - Color intensity: Activity intensity (brighter = more active)
   - Used for observing long-term trend changes

5. **Anomaly Alert List**
   - Sorted by risk level (high/medium/low)
   - Each alert contains: department, anomaly type, specific values, shift amount

### LLM Narrative Report Interpretation

LLM-generated Markdown reports contain:

- **Anomaly Summary**: List of all abnormal departments found in this period
- **Cause Analysis**: Possible explanations for each anomaly type (data fluctuations, seasonality, system switchover, etc.)
- **Recommended Actions**: Follow-up handling suggestions for different anomaly types

### JSON Output Format

```json
{
  "anomalies": [
    {
      "dept_code": "DEPT001",
      "anomaly_type": "rhythm_shift",
      "severity": "high",
      "details": {
        "baseline_peak_hour": 9,
        "current_peak_hour": 14,
        "shift_hours": 5
      }
    }
  ],
  "data_quality": {
    "DEPT001": { "coverage": 0.95, "warning": null },
    "DEPT002": { "coverage": 0.72, "warning": "coverage_below_80pct" }
  }
}
```

## Department Type Configuration

### Default Configuration

Five department types are preset in `config.py`:

```python
DEPT_TYPES = {
    "内科系": ["DEPT001", "DEPT002", ...],
    "外科系": ["DEPT003", "DEPT004", ...],
    "ICU": ["DEPT005"],
    "急诊": ["DEPT006"],
    "门诊": ["DEPT007"]
}
```

### Custom Configuration

Supports custom department classification via JSON file:

```json
{
  "内科系": ["NEURO", "CARDIO", "PULMO"],
  "外科系": ["SURG", "ORTHO"],
  "ICU": ["ICU"],
  "急诊": ["ER"],
  "门诊": ["OUTP"]
}
```

Usage:
```bash
node cli.js --input data/sample_his_log.csv --dept-types custom_types.json
```

### Configuration Notes

- Each department can only belong to one type
- Unconfigured departments are categorized as "Other"
- It is recommended to configure at least 3 months of historical data for accurate baseline

## FAQ

### Q: How much historical data is needed?

It is recommended to have **at least 3 months**, preferably 6 months or more. Too little data leads to inaccurate baselines and reduced anomaly detection sensitivity.

### Q: Which HIS system exported log formats are supported?

Three formats are supported:
- **CSV**: Department code, action type, timestamp (three required columns)
- **JSON**: Array format, each record containing `dept_code`, `action`, `timestamp` fields
- **Excel**: Same three columns, supports `.xlsx` and `.xls`

Field mapping can be customized via `config.py`.

### Q: Is an API Key required for LLM reports?

Optional. To generate natural language narrative reports, configure OpenAI API Key or compatible interface:

```bash
cp .env.example .env
# Edit .env, fill in OPENAI_API_KEY=sk-xxx
```

If not configured or using `--no-llm`, the system outputs structured JSON/Text reports.

### Q: How to handle departments with data coverage below 80%?

Departments with data coverage < 80% will be marked with **data quality warnings** in reports but will not be directly excluded:
- Departments below 80% will still be analyzed, but conclusion reliability is reduced
- It is recommended to make comprehensive judgments combined with data quality warnings

### Q: Can it be deployed as a web service?

The current version is a CLI tool, supporting Python API calls. For web services, CLI functionality can be wrapped via FastAPI, or Python modules under `src/` can be called directly.

### Q: Can the anomaly detection threshold be adjusted?

Yes. Edit threshold parameters in `config.py`:

```python
RHYTHM_SHIFT_THRESHOLD_HOURS = 2  # Rhythm shift threshold
NIGHT_ANOMALY_STD = 2             # Nighttime anomaly standard deviation multiplier
AMPLITUDE_CHANGE_THRESHOLD = 0.3   # Intensity sudden change threshold (30%)
COVERAGE_WARNING_THRESHOLD = 0.8    # Data coverage warning threshold
```

### Q: Are multilingual reports supported?

Currently supports Chinese reports (LLM report language depends on API configuration). English output can be achieved via `--locale en` parameter (future version support).
