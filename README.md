# DysleCheck — Dyslexia & Attention Screening System

## Setup & Run

```bash
pip install flask pandas numpy scikit-learn
python app.py
```

Then open: http://localhost:5000

## Login
Enter any Child ID from the dataset (C00001 to C03000).
Sample IDs to try:
- C00001 — Moderate Risk
- C00003 — High Risk (Ananya Jain)
- C00010 — Moderate Risk
- C00025 — High Risk

## Project Structure
```
dyslexia_app/
├── app.py                            # Flask backend + ML model
├── templates/
│   ├── index.html                    # Landing page + login
│   └── dashboard.html               # Full analytics dashboard
├── Dyslexia_Attention_Screen_Dataset.csv
└── requirements.txt
```

## Features
- Student ID login validated against dataset
- Random Forest ML classifier for risk prediction
- Radar chart, bar charts, doughnut charts
- Grade-level comparison
- Dataset-wide percentile ranking
- Feature importance visualization
- Professional evaluation display
- Disclaimer for clinical use

## Disclaimer
This is a screening tool only. Not a clinical diagnosis.
