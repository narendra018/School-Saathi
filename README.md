---
title: SchoolSaathi
emoji: 🏫
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# SchoolSaathi: early warning and support platform

One server runs everything: the web app, sign-in, saved records, and the AI models.

## Run it on your computer
Needs Python 3.11 or newer. Tree-model explanations use the optional `shap` library; the scripts install it if they can.
```
./run.sh        # macOS / Linux
run.bat         # Windows
```
Open **http://127.0.0.1:8000**. The first start trains the models (about a minute).

## Put it online (free)

### Option A: Hugging Face Spaces (recommended, 16 GB RAM)
1. Create a free account at huggingface.co, then **New Space**. Choose **Docker** and **Blank**.
2. Upload everything in this folder (`Dockerfile`, `requirements.txt`, `README.md`, `server/`, `static/`) with **Files > Add file > Upload files**.
3. Wait for the build (5 to 10 minutes, it trains the models once). Your site is at `https://YOUR-NAME-YOUR-SPACE.hf.space`.
4. Free Spaces go to sleep when idle. Open the link a few minutes before you present.

### Option B: Render
1. Put this folder in a GitHub repository.
2. On render.com choose **New > Blueprint**, pick the repository, and deploy (the free plan works).
3. The free plan sleeps after 15 minutes idle and takes about a minute to wake. Open it before presenting.

### Before real use
In the host's settings, add the variables below, then redeploy. Free hosts reset saved records and sign-ins whenever they restart or redeploy, so attach a persistent disk or database before using real data.

| Variable | Purpose |
|---|---|
| `SCHOOLSAATHI_TEACHER_PASSWORD`, `SCHOOLSAATHI_PRINCIPAL_PASSWORD`, `SCHOOLSAATHI_CRC_PASSWORD` | Real passwords (set before the first start) |
| `SCHOOLSAATHI_DEMO=0` | Hide the demo credentials on the login page |
| `SCHOOLSAATHI_DATA` | Folder for the database and trained model |
| `SCHOOLSAATHI_FAST=1` | Smaller model search when training on small hosts (already on in the Docker image) |

## Demo accounts (shown on the login page while `SCHOOLSAATHI_DEMO=1`)
| Role | User ID | Password |
|---|---|---|
| Teacher | hetal.shah | Teacher@2026 |
| Principal | principal | Principal@2026 |
| CRC Officer (view-only) | crc.joshi | Crc@2026 |

## What is inside
| Page | What it does |
|---|---|
| Dashboard, Students, Attendance Entry, Interventions, Gujarati Notifications, Analytics | The working app with the explainable rule-based score. Records are saved on the server and shared by all staff |
| AI Model Lab | Download a synthetic sample CSV, or upload your own labelled CSV, to train and compare models. Then run a prediction with a "why this score" explanation |
| Student profile | Shows the AI model prediction and its reasons next to the rule-based score |
| Model Evaluation | All models compared, ROC curves, confusion matrix, feature drivers, and model versus rules on the students |
| Settings | Theme, roles, audit trail, and a principal-only reset of the records |

## Models evaluated
Scored on the same 20% hold-out set, plus 5-fold cross-validation on the rest.
1. **Rule-based weighted score** (baseline, not trained).
2. **Logistic regression**: readable, with exact contributions.
3. **Gradient boosting**: explained with SHAP.
4. **Random forest**: explained with SHAP.

Hyper-parameters are tuned by randomised search and each model's flag threshold is chosen on the training split only.
The threshold has the fewest false alarms while still catching at least 70% of dropouts. The simplest model within
0.01 cross-validated ROC-AUC of the best one is selected. Metrics: ROC-AUC, PR-AUC, recall, precision, F1, accuracy,
balanced accuracy, cross-validated AUC and the confusion matrix. Always predicting "stays" scores about 86% accuracy on the
demo data, so judge models by recall and precision.

## Honest limits
- The model that ships is trained on **synthetic** data, so its metrics only prove the pipeline works. On that data the best
  possible ROC-AUC is about 0.87 and the selected model already reaches it. Train on approved, anonymised, real records before drawing conclusions.
- Records start as 60 **fictional** students. They are saved as one shared document on the server. If two people save at the
  same moment, the later one is asked to reload.
- A teacher only sees their own classes in the web app, but the server sends the whole document to every signed-in user.
  Before real data, move to per-record access checks on the server.
- Scores are model outputs, not verified probabilities for real children. Every flag needs a teacher's review.
- Notifications are simulated and nothing is sent to families.

## Security notes
Passwords are hashed with scrypt, sessions expire after 8 hours, five wrong attempts lock an account for 30 seconds,
and uploads are limited to 10 MB. Serve over HTTPS (the hosts above do this for you).

## Tests
`pip install pytest && pytest -q` checks sign-in, roles, lockout, shared records, evaluation, prediction, training and SHAP for every model.
