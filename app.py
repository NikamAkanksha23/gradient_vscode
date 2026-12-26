import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

BASE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE, "model.pkl"), "rb") as f:
    model = pickle.load(f)

# The model was trained with a "Name" column, but its encoder was not saved.
# A fixed code is used here. Retrain without Name to remove this.
NAME_CODE = 480

# form key, label, model column, min, max, default
NUMBERS = [
    ("rate", "Attendance rate (%)", "AttendanceRate", 0, 100, 85),
    ("weekly", "Study hours per week", "StudyHoursPerWeek", 0, 60, 15),
    ("extra", "Extracurricular activities", "ExtracurricularActivities", 0, 3, 1),
    ("hours", "Study hours (second record)", "Study Hours", 0, 12, 3),
    ("attend", "Attendance (second record, %)", "Attendance (%)", 0, 100, 80),
]
# Assumed label encoding (alphabetical / False=0): check against your notebook
CHOICES = [
    ("gender", "Gender", "Gender", {"Female": 0, "Male": 1}),
    ("online", "Online classes taken", "Online Classes Taken", {"No": 0, "Yes": 1}),
]

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Student performance predictor</title>
<style>
:root{--bg:#e9eef6;--card:#fff;--ink:#14213d;--line:#c5cfe0;--accent:#2746c7;--mark:#ffe27a;color-scheme:light}
@media(prefers-color-scheme:dark){:root{--bg:#0f1628;--card:#18223a;--ink:#e8edf8;--line:#34425f;--accent:#8ea2ff;--mark:#5c4b00;color-scheme:dark}}
*{box-sizing:border-box}
body{margin:0;padding:2rem 1rem;background:var(--bg);color:var(--ink);font:16px/1.5 Georgia,serif}
main{max-width:42rem;margin:auto;background:var(--card);padding:2rem;border-top:8px solid var(--accent)}
h1{margin:0 0 1.5rem;line-height:1.2}
form{display:grid;grid-template-columns:repeat(auto-fit,minmax(15rem,1fr));gap:1rem}
input,select{width:100%;padding:.6rem;font:inherit;color:var(--ink);background:var(--card);border:1px solid var(--line);border-radius:4px}
button{grid-column:1/-1;padding:.8rem;font:bold 1rem Georgia,serif;background:var(--accent);color:var(--card);border:0;border-radius:4px;cursor:pointer}
.result{margin-top:1.5rem;padding:1rem;background:var(--mark);font-size:1.4rem}
</style></head><body><main>
<h1>Student performance predictor</h1>
<form method="post">
{% for k,label,col,lo,hi,d in numbers %}
<label>{{label}}<input type="number" name="{{k}}" min="{{lo}}" max="{{hi}}" step="{{1 if k=='extra' else 'any'}}" value="{{form.get(k,d)}}" required></label>
{% endfor %}
{% for k,label,col,opts in choices %}
<label>{{label}}<select name="{{k}}">{% for o in opts %}<option {{'selected' if form.get(k)==o}}>{{o}}</option>{% endfor %}</select></label>
{% endfor %}
<button>Predict final grade</button>
</form>
{% if grade is not none %}<div class="result">Predicted final grade: <strong>{{grade}}</strong></div>{% endif %}
{% if error %}<div class="result">{{error}}</div>{% endif %}
</main></body></html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    grade = error = None
    if request.method == "POST":
        try:
            row = {"Name": NAME_CODE}
            for key, label, col, lo, hi, _ in NUMBERS:
                value = float(request.form[key])
                if not lo <= value <= hi:
                    raise ValueError(f"{label} must be between {lo} and {hi}.")
                row[col] = value
            for key, _, col, options in CHOICES:
                row[col] = options[request.form[key]]
            X = pd.DataFrame([row], columns=model.feature_names_in_)
            grade = int(model.predict(X)[0])
        except (KeyError, ValueError) as exc:
            error = f"Check your input: {exc}"
    return render_template_string(PAGE, numbers=NUMBERS, choices=CHOICES,
                                  form=request.form, grade=grade, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
