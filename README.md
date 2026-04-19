# Anomaly Detection in System Data Using Python
Built an end-to-end anomaly detection pipeline using Python, combining statistical analysis and machine learning to identify unusual patterns in system performance data.

This project simulates real-world system monitoring scenarios by generating and analyzing structured event data across metrics such as CPU usage, memory usage, network traffic, disk I/O, and authentication activity. It applies Z-score analysis alongside an Isolation Forest model to detect anomalies, producing both structured outputs and visual insights to support monitoring and decision-making.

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
