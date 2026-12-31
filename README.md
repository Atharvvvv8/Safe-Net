# SafeNet AI
### Intelligent Network Anomaly Detection System

SafeNet AI is a machine learning-based network anomaly detection system designed to identify suspicious network traffic and classify potential cyber threats through an interactive security analytics dashboard.

The project combines machine learning models with a Streamlit-based interface to provide network traffic analysis, threat classification, and model performance insights.

## Features

- **Binary Threat Detection:** Classifies network traffic as Benign or Malicious.
- **Multiclass Classification:** Identifies different categories of network attacks.
- **AI Detection Lab:** Upload CSV network traffic data for analysis.
- **Threat Analytics:** Explore detected threats and traffic patterns.
- **Model Performance:** View evaluation metrics and model comparisons.
- **Interactive Dashboard:** Dark SOC-inspired interface with Plotly visualizations.
- **Export Results:** Download detection results for further analysis.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas & NumPy | Data processing |
| Scikit-learn | Machine learning |
| Joblib | Model loading |
| Streamlit | Interactive dashboard |
| Plotly | Data visualization |

## Machine Learning Models

SafeNet AI uses two trained machine learning models:

| Detection Type | Best Model | Accuracy |
|---|---|---:|
| Binary Classification | Decision Tree | 96.98% |
| Multiclass Classification | Random Forest | 85.61% |

These results are from the project's sampled dataset evaluation. They should not be interpreted as guaranteed real-world detection performance.

## Project Architecture

1. Network traffic dataset collection.
2. Data inspection and preprocessing.
3. Feature engineering and transformation.
4. Model training and comparison.
5. Model evaluation and validation.
6. Integration with the Streamlit dashboard.
7. CSV-based threat detection and visualization.

## Dataset

This project uses the **NF-UQ-NIDS-v2** network intrusion detection dataset.

The training workflow used a processed sample of 86,917 records and 41 features after preprocessing.

The original raw dataset is not included in this repository.

Please check the dataset provider's terms before redistributing the dataset or derived data.

## Installation

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd SafeNet-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Download the multiclass model

The large multiclass model is distributed separately because of its file size.

Download `best_multiclass_model.joblib` from the project's GitHub Release and place it inside:

```text
models/audited/best_multiclass_model.joblib
```

The binary model is included in the repository.

### 6. Run SafeNet AI

```bash
streamlit run app.py
```

## Important Project Limitation

SafeNet AI currently performs **offline, CSV-based network traffic analysis**.

It does not currently perform continuous live network monitoring or automatically block malicious traffic.

The project is intended for educational, research, and defensive cybersecurity purposes.

## Future Enhancements

- Authorized live network traffic monitoring.
- Real-time anomaly detection.
- Advanced alerting and notification system.
- Improved detection using additional datasets.
- Model optimization and deployment improvements.

## Author

**Atharva Pramod Tambadkar**

Information Technology Engineering Student

Interested in Networking and Cybersecurity.

---

*SafeNet AI | Intelligent Network Anomaly Detection*