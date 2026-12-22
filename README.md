# AI Student Placement Predictor

**Live demo:** https://placement-predictor-qxjp.onrender.com (free tier — first load after idle may take ~50 seconds)

A Flask web app that predicts whether a student is likely to be placed, using a Random Forest model trained on academic and skill data. Along with the prediction, it shows a placement probability, readiness scores, strengths and weak areas, recommended companies and job role, an expected salary estimate, and a 4-week improvement roadmap.

## Features

- Placed / Not Placed prediction with probability from a trained Random Forest model
- Model accuracy displayed on the landing page
- Readiness dashboard: placement, interview, technical, and soft-skill scores
- Strengths, weak areas, and skill recommendations from the full student profile
- Recommended companies, job role, and expected package based on probability
- Prioritised 4-week career roadmap
- Glassmorphism UI with a full-screen background

## Tech Stack

| Layer | Technologies |
| --- | --- |
| Backend | Python, Flask |
| Machine Learning | scikit-learn (Random Forest), pandas, NumPy, joblib |
| Frontend | HTML, CSS (glassmorphism), Jinja2 templates |
| Data | `placement.csv` — 600 student records |

## How It Works

The model is trained on five features — CGPA, aptitude score, communication score, projects completed, and internships completed — to predict the `Placed` outcome. Extra profile inputs (programming, DSA, certifications, hackathons, GitHub portfolio, resume) drive the dashboard analytics through transparent rules.

## Getting Started

```bash
git clone https://github.com/rmarulbabu/Placement-predictor.git
cd Placement-predictor
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:5000> in your browser.

Optional environment variables: `HOST`, `PORT`, and `FLASK_DEBUG=1` for local debugging.

## Retraining the Model

```bash
python train_model.py
```

This retrains the Random Forest on `placement.csv`, prints the test accuracy, and saves the model to `placement_model.pkl`.

## Project Structure

```text
Placement-predictor/
├── app.py                  # Flask app, prediction + dashboard logic
├── train_model.py          # Model training script
├── placement.csv           # Training dataset (600 records)
├── placement_model.pkl     # Trained Random Forest model
├── requirements.txt
├── templates/
│   └── index.html          # Landing page, form, and result dashboard
└── static/
    ├── style.css
    └── images/background.jpg
```

## Author

**Arul Babu** — Computer Science Engineering student and aspiring full-stack developer, Coimbatore, Tamil Nadu, India.

- GitHub: [github.com/rmarulbabu](https://github.com/rmarulbabu)
- Portfolio: [codebyarul.onrender.com](https://codebyarul.onrender.com/)
