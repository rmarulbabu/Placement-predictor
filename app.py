"""
app.py
------
Flask backend for the AI Student Placement Predictor (premium UI edition).

It loads the trained Random Forest model, computes the model's accuracy for
display, serves the landing page, accepts the form input, makes a prediction,
and renders a result card + an analytics dashboard.

The core Placed / Not-Placed prediction and its probability come from the
existing Random Forest model (trained on the original 5 features). The newer
profile inputs (programming, DSA, certifications, etc.) drive the additional
dashboard analytics through simple, transparent rules — so nothing about the
trained model needs to change.

Run with:  python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, abort, render_template, request
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)

# The five features, in the exact order used during training.
FEATURE_COLUMNS = [
    "CGPA",
    "Aptitude_Score",
    "Communication_Score",
    "Projects_Completed",
    "Internships_Completed",
]

# Load the trained model once when the app starts.
model = joblib.load(BASE_DIR / "placement_model.pkl")


def compute_model_accuracy():
    """Recreate the same test split used in training to report accuracy."""
    try:
        data = pd.read_csv(BASE_DIR / "placement.csv")
        X = data[FEATURE_COLUMNS]
        y = data["Placed"]
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        return round(accuracy_score(y_test, model.predict(X_test)) * 100, 1)
    except Exception:
        return None


MODEL_ACCURACY = compute_model_accuracy()


# ---------------------------------------------------------------------------
# Recommendation / analysis helpers
# ---------------------------------------------------------------------------
def recommend_companies(probability):
    """Return recommended companies based on the placement probability."""
    if probability >= 95:
        return ["Google", "Microsoft", "Amazon", "Adobe", "Atlassian"]
    elif probability >= 90:
        return ["Zoho", "Freshworks", "Oracle", "Cisco"]
    elif probability >= 80:
        return ["Infosys", "TCS", "Accenture", "Capgemini"]
    else:
        return ["Improve your skills before applying."]


def skills_to_improve(cgpa, aptitude, communication, projects, internships):
    """Original skill suggestions shown in the existing result card."""
    suggestions = []
    if cgpa < 7.5:
        suggestions.append("Increase your CGPA")
    if aptitude < 70:
        suggestions.append("Improve DSA & Problem Solving")
    if communication < 70:
        suggestions.append("Improve Communication")
    if projects < 2:
        suggestions.append("Build More Projects")
    if internships == 0:
        suggestions.append("Complete an Internship")
    if not suggestions:
        suggestions.append("Great profile! Keep sharpening DSA, SQL & System Design.")
    return suggestions


def placement_level(probability):
    """Return (label, css_class) for the candidate-level badge."""
    if probability >= 90:
        return "Elite Candidate", "level-elite"
    elif probability >= 80:
        return "Excellent Candidate", "level-excellent"
    elif probability >= 60:
        return "Average Candidate", "level-average"
    else:
        return "Needs Improvement", "level-needs"


def expected_salary(probability):
    """Estimate an expected package (LPA) from the placement probability."""
    if probability >= 95:
        return "12 LPA"
    elif probability >= 90:
        return "8 LPA"
    elif probability >= 80:
        return "5.5 LPA"
    else:
        return "3.5 LPA"


def recommend_role(programming, dsa, projects, communication, aptitude):
    """Recommend a job role from the technical / soft-skill profile."""
    if programming >= 80 and dsa >= 80 and projects >= 3:
        return "Machine Learning Engineer"
    if programming >= 80 and dsa >= 75:
        return "Software Engineer"
    if dsa >= 70 and programming >= 60:
        return "Backend Developer"
    if programming >= 70 and projects >= 3:
        return "Full Stack Developer"
    if aptitude >= 70 and communication >= 70:
        return "Data Analyst"
    return "Python Developer"


def _clamp(value):
    return max(0, min(100, value))


def readiness_scores(cgpa, aptitude, communication, projects, internships,
                     programming, dsa, certifications, hackathons,
                     github, resume):
    """Compute four 0-100 readiness scores from the full profile."""
    cgpa100 = cgpa * 10
    proj = min(projects, 5) / 5 * 100
    intern = min(internships, 3) / 3 * 100
    cert = min(certifications, 5) / 5 * 100
    hack = min(hackathons, 3) / 3 * 100
    gh = 100 if github == "Yes" else 0
    res = 100 if resume == "Yes" else 0

    technical = _clamp(0.35 * programming + 0.35 * dsa + 0.20 * proj + 0.10 * cert)
    soft = _clamp(0.50 * communication + 0.25 * hack + 0.25 * intern)
    interview = _clamp(0.35 * dsa + 0.25 * aptitude + 0.20 * programming + 0.20 * communication)
    placement = _clamp(
        0.20 * cgpa100 + 0.15 * aptitude + 0.15 * technical + 0.15 * communication
        + 0.10 * intern + 0.10 * proj + 0.05 * cert + 0.05 * gh + 0.05 * res
    )
    return {
        "placement": round(placement),
        "interview": round(interview),
        "technical": round(technical),
        "soft": round(soft),
    }


def analyze_strengths(cgpa, aptitude, communication, projects, internships,
                      programming, dsa, certifications, hackathons, github):
    """Return a list of the candidate's strengths."""
    s = []
    if cgpa >= 8:
        s.append("Excellent CGPA")
    if communication >= 75:
        s.append("Strong Communication")
    if projects >= 3:
        s.append("Good Projects")
    if internships >= 1:
        s.append("Internship Experience")
    if programming >= 75:
        s.append("Strong Programming")
    if dsa >= 75:
        s.append("Strong DSA")
    if aptitude >= 75:
        s.append("Sharp Aptitude")
    if certifications >= 2:
        s.append("Well Certified")
    if hackathons >= 1:
        s.append("Hackathon Experience")
    if github == "Yes":
        s.append("Active GitHub Portfolio")
    if not s:
        s.append("Building foundational skills")
    return s


def analyze_weaknesses(cgpa, aptitude, communication, projects, internships,
                       programming, dsa, certifications, hackathons,
                       github, resume):
    """Return a list of the candidate's weak areas."""
    w = []
    if cgpa < 7:
        w.append("Low CGPA")
    if aptitude < 70:
        w.append("Low Aptitude")
    if communication < 65:
        w.append("Weak Communication")
    if projects < 2:
        w.append("Few Projects")
    if internships == 0:
        w.append("No Internship")
    if programming < 60:
        w.append("Low Programming Skill")
    if dsa < 60:
        w.append("Weak DSA")
    if certifications == 0:
        w.append("No Certifications")
    if hackathons == 0:
        w.append("No Hackathons")
    if github == "No":
        w.append("No GitHub Portfolio")
    if resume == "No":
        w.append("No Resume Uploaded")
    if not w:
        w.append("No major weak areas")
    return w


def skill_recommendations(aptitude, communication, projects, internships,
                          programming, dsa, certifications, hackathons, github):
    """Detailed skill recommendations based on the full profile."""
    r = []
    if dsa < 70:
        r.append("Learn Data Structures")
    if aptitude < 70:
        r.append("Practice Aptitude")
    if communication < 70:
        r.append("Improve Communication")
    if internships == 0:
        r.append("Complete an Internship")
    if projects < 2:
        r.append("Build More Projects")
    if programming < 70:
        r.append("Learn Python")
    if projects < 3:
        r.append("Learn SQL")
    if github == "No":
        r.append("Create GitHub Portfolio")
    if certifications == 0:
        r.append("Earn Certifications")
    if hackathons == 0:
        r.append("Participate in Hackathons")
    if not r:
        r.append("Keep sharpening DSA & System Design")
    return r


def career_roadmap(aptitude, communication, projects, internships,
                   programming, dsa, github, certifications):
    """Build a simple prioritised 4-week roadmap."""
    tasks = []
    if aptitude < 70:
        tasks.append("Practice Aptitude daily")
    if dsa < 70:
        tasks.append("Learn Data Structures & Algorithms")
    if programming < 70:
        tasks.append("Strengthen Python programming")
    if projects < 3:
        tasks.append("Build a Flask project")
    if internships == 0:
        tasks.append("Apply for internships")
    if github == "No":
        tasks.append("Create a GitHub portfolio")
    if certifications == 0:
        tasks.append("Earn a certification")
    # Pad with sensible growth tasks so there are always four weeks.
    for extra in ["Learn SQL", "Build a full-stack project",
                  "Solve mock interview questions", "Complete Mock Interviews"]:
        if len(tasks) < 4 and extra not in tasks:
            tasks.append(extra)
    tasks = tasks[:4]
    return [{"week": i + 1, "task": t} for i, t in enumerate(tasks)]


@app.route("/")
def home():
    """Show the landing page with the input form."""
    return render_template("index.html", accuracy=MODEL_ACCURACY)


@app.route("/predict", methods=["POST"])
def predict():
    """Read form data, make a prediction, and render the result + dashboard."""
    # --- Existing inputs (unchanged) ---
    student_name = request.form.get("student_name", "Student").strip() or "Student"
    try:
        cgpa = float(request.form["cgpa"])
        aptitude = float(request.form["aptitude"])
        communication = float(request.form["communication"])
        projects = int(request.form["projects"])
        internships = int(request.form["internships"])
    except (KeyError, TypeError, ValueError):
        abort(400, description="Please fill in all required fields with valid numbers.")

    # --- New profile inputs (added features) ---
    department = request.form.get("department", "").strip() or "N/A"
    year_of_study = request.form.get("year_of_study", "").strip() or "N/A"
    try:
        tenth = float(request.form.get("tenth_percentage") or 0)
        twelfth = float(request.form.get("twelfth_percentage") or 0)
        programming = float(request.form.get("programming_skill") or 0)
        dsa = float(request.form.get("dsa_skill") or 0)
        certifications = int(request.form.get("certifications") or 0)
        hackathons = int(request.form.get("hackathons") or 0)
    except (TypeError, ValueError):
        abort(400, description="Please enter valid numbers in the profile fields.")
    github = request.form.get("github_portfolio", "No")
    resume = request.form.get("resume_uploaded", "No")

    # --- Prediction from the existing model (unchanged) ---
    input_df = pd.DataFrame(
        [[cgpa, aptitude, communication, projects, internships]],
        columns=FEATURE_COLUMNS,
    )
    prediction = int(model.predict(input_df)[0])
    placed_index = list(model.classes_).index(1)
    probability = round(float(model.predict_proba(input_df)[0][placed_index]) * 100, 2)
    prediction_label = "Placed" if prediction == 1 else "Not Placed"

    # --- Existing result-card data (unchanged) ---
    companies = recommend_companies(probability)
    skills = skills_to_improve(cgpa, aptitude, communication, projects, internships)

    # --- New dashboard analytics ---
    level_label, level_class = placement_level(probability)
    confidence = round(max(probability, 100 - probability), 1)
    scores = readiness_scores(
        cgpa, aptitude, communication, projects, internships,
        programming, dsa, certifications, hackathons, github, resume,
    )
    readiness = [
        {"label": "Placement Readiness", "value": scores["placement"]},
        {"label": "Interview Readiness", "value": scores["interview"]},
        {"label": "Technical Readiness", "value": scores["technical"]},
        {"label": "Soft Skill Readiness", "value": scores["soft"]},
    ]
    strengths = analyze_strengths(
        cgpa, aptitude, communication, projects, internships,
        programming, dsa, certifications, hackathons, github,
    )
    weaknesses = analyze_weaknesses(
        cgpa, aptitude, communication, projects, internships,
        programming, dsa, certifications, hackathons, github, resume,
    )
    skill_recs = skill_recommendations(
        aptitude, communication, projects, internships,
        programming, dsa, certifications, hackathons, github,
    )
    roadmap = career_roadmap(
        aptitude, communication, projects, internships,
        programming, dsa, github, certifications,
    )

    return render_template(
        "index.html",
        accuracy=MODEL_ACCURACY,
        show_result=True,
        # existing result card
        student_name=student_name,
        prediction_label=prediction_label,
        is_placed=(prediction == 1),
        probability=probability,
        companies=companies,
        no_company_match=(probability < 80),
        skills=skills,
        # new dashboard
        department=department,
        year_of_study=year_of_study,
        level_label=level_label,
        level_class=level_class,
        confidence=confidence,
        salary=expected_salary(probability),
        job_role=recommend_role(programming, dsa, projects, communication, aptitude),
        readiness=readiness,
        strengths=strengths,
        weaknesses=weaknesses,
        skill_recs=skill_recs,
        roadmap=roadmap,
    )


if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG", "").lower() in ("1", "true", "yes"),
    )
