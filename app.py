import os
import pickle
import sys

import numpy as np
import pandas as pd
import sklearn._loss._loss
from flask import Flask, render_template_string, request

app = Flask(__name__)

# model.pkl refers to a module called "_loss"; point that name at scikit-learn's copy.
sys.modules["_loss"] = sklearn._loss._loss

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "model.pkl"), "rb") as f:
    model = pickle.load(f)

# The model was trained on encoded student names, and the encoder was not saved.
# A name should not decide a grade, so we average over all name codes instead.
NAME_CODES = np.arange(960)

# key, label, min, max, step, default
NUMBERS = [
    ("attendance", "Attendance rate (%)", 50, 100, 1, 85),
    ("weekly", "Study hours per week", 0, 40, 1, 15),
    ("daily", "Extra study hours (dataset “Study Hours”)", 0, 5, 0.5, 2),
    ("activities", "Extracurricular activities", 0, 3, 1, 1),
]
# Assumed encodings (alphabetical label encoding)
CHOICES = [
    ("gender", "Gender", [(0, "Female"), (1, "Male")]),
    ("online", "Online classes taken", [(0, "No"), (1, "Yes")]),
]


def predict(v):
    row = {
        "Gender": v["gender"],
        "AttendanceRate": v["attendance"],
        "StudyHoursPerWeek": v["weekly"],
        "ExtracurricularActivities": v["activities"],
        "Study Hours": v["daily"],
        "Attendance (%)": v["attendance"],
        "Online Classes Taken": v["online"],
        "AttendanceRate ": v["attendance"],  # duplicate column in training data
    }
    frame = pd.DataFrame(row, index=range(len(NAME_CODES)))
    frame["Name"] = NAME_CODES
    probs = model.predict_proba(frame[list(model.feature_names_in_)]).mean(axis=0)
    order = probs.argsort()[::-1][:3]
    return [(int(model.classes_[i]), round(float(probs[i]) * 100, 1)) for i in order]


def read_form(form):
    values = {}
    for key, label, low, high, _, _ in NUMBERS:
        try:
            x = float(form.get(key, ""))
        except ValueError:
            raise ValueError(f"Enter a number for {label}.")
        if not low <= x <= high:
            raise ValueError(f"{label} must be between {low} and {high}.")
        values[key] = x
    for key, label, options in CHOICES:
        allowed = {str(code): code for code, _ in options}
        if form.get(key) not in allowed:
            raise ValueError(f"Choose a value for {label}.")
        values[key] = allowed[form[key]]
    return values


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Student performance predictor</title>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:wght@600&family=Atkinson+Hyperlegible:wght@400;700&display=swap" rel="stylesheet">
<style>
:root{--board:#17463a;--chalk:#f3f7f2;--paper:#fff;--ink:#14241f;--mark:#f2c14e;--line:#cdd9d3;--bad:#a4232b}
*{box-sizing:border-box}
body{margin:0;background:var(--chalk);color:var(--ink);font:16px/1.5 'Atkinson Hyperlegible',system-ui,sans-serif}
header{background:var(--board);color:var(--chalk);padding:40px 20px 96px}
header div,main{max-width:940px;margin:auto}
h1{font:600 clamp(2rem,5vw,3rem)/1.1 Fraunces,Georgia,serif;margin:0 0 8px}
main{display:grid;grid-template-columns:1.4fr 1fr;gap:20px;margin-top:-64px;padding:0 16px 40px}
section,form{background:var(--paper);border:1px solid var(--line);border-radius:10px;padding:24px}
form{display:grid;grid-template-columns:1fr 1fr;gap:16px}
label{display:flex;flex-direction:column;justify-content:space-between;gap:6px;font-weight:700}
input,select{font:inherit;width:100%;padding:11px;border:1px solid var(--line);border-radius:6px;background:var(--paper);color:var(--ink)}
.wide{grid-column:1/-1}
button{font:700 1.05rem 'Atkinson Hyperlegible',sans-serif;background:var(--mark);color:var(--ink);border:0;border-radius:6px;padding:14px;cursor:pointer}
input:focus-visible,select:focus-visible,button:focus-visible{outline:3px solid var(--board);outline-offset:2px}
h2{margin:0 0 12px;font:600 1.3rem Fraunces,Georgia,serif}
.score{font:600 6rem/1 Fraunces,Georgia,serif;color:var(--board);border-bottom:6px solid var(--mark);display:inline-block;margin-bottom:20px}
.bar{height:10px;background:var(--line);border-radius:5px;margin:4px 0 14px}
.bar i{display:block;height:100%;background:var(--board);border-radius:5px}
.error{color:var(--bad);font-weight:700}
small{display:block;margin-top:16px}
@media(max-width:720px){main,form{grid-template-columns:1fr}}
</style>
</head>
<body>
<header><div>
<h1>Student performance predictor</h1>
<p>Enter a student's study habits to estimate their final grade with a gradient boosting model.</p>
</div></header>
<main>
<form method="post">
  <label class="wide">Student name
    <input name="name" maxlength="60" value="{{ form.get('name','') }}" placeholder="Shown on the result only">
  </label>
  {% for key,label,low,high,step,default in numbers %}
  <label>{{ label }}
    <input type="number" name="{{ key }}" min="{{ low }}" max="{{ high }}" step="{{ step }}" value="{{ form.get(key, default) }}" required>
  </label>
  {% endfor %}
  {% for key,label,options in choices %}
  <label>{{ label }}
    <select name="{{ key }}">
      {% for code,text in options %}<option value="{{ code }}" {% if form.get(key)==code|string %}selected{% endif %}>{{ text }}</option>{% endfor %}
    </select>
  </label>
  {% endfor %}
  <button class="wide">Predict grade</button>
</form>
<section aria-live="polite">
  {% if error %}<p class="error">{{ error }}</p>
  {% elif result %}
    <h2>Predicted grade{% if form.get('name') %} for {{ form['name'] }}{% endif %}</h2>
    <div class="score">{{ result[0][0] }}</div>
    {% for grade,pct in result %}
      <div>Grade {{ grade }}: {{ pct }}%</div>
      <div class="bar"><i style="width:{{ pct }}%"></i></div>
    {% endfor %}
    <small>An estimate for learning purposes. Do not use it to make decisions about a student.</small>
  {% else %}
    <h2>No prediction yet</h2>
    <p>Fill in the details and select Predict grade.</p>
  {% endif %}
</section>
</main>
</body>
</html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            result = predict(read_form(request.form))
        except ValueError as e:
            error = str(e)
    return render_template_string(PAGE, numbers=NUMBERS, choices=CHOICES,
                                  form=request.form, result=result, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
