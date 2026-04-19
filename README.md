# Anomaly Detection in System Data Using Python
This project simulates real-world system monitoring data and applies machine learning to detect anomalies in operational metrics.

Built using Python and machine learning techniques, this system identifies anomalies in structured system event data. It demonstrates a simple workflow for detecting unusual behavior in metrics such as CPU usage, memory usage, network traffic, disk I/O, and failed login attempts.

## Features
- Detects anomalies using Z-score analysis
- Detects anomalies using Isolation Forest
- Exports anomaly results to CSV
- Generates charts for analysis

## Tech Stack
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Project Structure
- `src/anomaly_detection.py` → main Python script
- `data/system_events.csv` → sample dataset
- `output/anomalies_detected.csv` → anomaly detection results
- `output/cpu_usage_anomalies.png` → line chart of CPU anomalies
- `output/scatter_anomalies.png` → anomaly scatter plot

## How to Run
```bash
pip install -r requirements.txt
python src/anomaly_detection.py
```
## Sample Output

### CPU Usage Anomalies

![CPU Usage Anomalies](output/cpu_usage_anomalies.png)
