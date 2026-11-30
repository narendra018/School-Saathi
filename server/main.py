"""SchoolSaathi web server: sign-in, AI model service and the web app, in one process."""
import io
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from . import auth, ml
from .store import Store

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("SCHOOLSAATHI_DATA", ROOT / "data"))
DEMO = os.environ.get("SCHOOLSAATHI_DEMO", "1") == "1"
MAX_UPLOAD = 10 * 1024 * 1024
STATE = {}
STORE = {}
KEY = "school-1"
MAX_STATE = 3 * 1024 * 1024


@asynccontextmanager
async def lifespan(app):
    DATA.mkdir(parents=True, exist_ok=True)
    auth.init(DATA / "schoolsaathi.db")
    STORE["s"] = Store(DATA / "schoolsaathi.db")
    path = DATA / "model.joblib"
    if path.exists():
        STATE["m"] = joblib.load(path)
    if "m" not in STATE or "flag_threshold" not in STATE["m"]:  # missing or an older model: retrain  # first run: a synthetic demo model so every page works immediately
        STATE["m"] = ml.train_and_evaluate(ml.synthetic_dataset(), "SYNTHETIC demo data (for testing only)")
        joblib.dump(STATE["m"], path)
    yield


app = FastAPI(title="SchoolSaathi", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def current(authorization: str | None = Header(None)):
    tok = authorization[7:] if authorization and authorization.lower().startswith("bearer ") else None
    user = auth.user_for(tok) if tok else None
    if not user:
        raise HTTPException(401, "Please sign in.")
    user["token"] = tok
    return user


class Login(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(max_length=128)
    role: str = Field(max_length=16)


class Student(BaseModel):
    attendance_pct: float = Field(ge=0, le=100)
    consecutive_absences: float = Field(ge=0, le=60)
    attendance_drop_points: float = Field(ge=0, le=100)
    marks_latest_pct: float = Field(ge=0, le=100)
    grades_declining: int = Field(ge=0, le=1)
    financial_support_needed: int = Field(ge=0, le=1)
    migration_barrier: int = Field(ge=0, le=1)
    engagement_concern: int = Field(ge=0, le=1)
    health_or_distance_barrier: int = Field(ge=0, le=1)
    three_month_attendance_decline: int = Field(ge=0, le=1)
    weekday_absence_pattern: int = Field(ge=0, le=1)


class Item(Student):
    id: str = Field(max_length=32)


class Batch(BaseModel):
    students: list[Item] = Field(max_length=500)


def band(p):
    t = STATE["m"]["flag_threshold"]
    return "High" if p >= max(0.5, t) else "Medium" if p >= t else "Low"


@app.get("/api/health")
def health():
    return {"ok": True, "model": STATE["m"]["selected"]}


@app.get("/api/config")
def config():
    return {"demo": auth.demo_credentials() if DEMO else None}


@app.post("/api/login")
def login(b: Login):
    try:
        res = auth.login(b.username, b.password, b.role)
    except auth.Locked as e:
        raise HTTPException(429, f"Too many attempts. Try again in {e.seconds} seconds.")
    if not res:
        raise HTTPException(401, "Incorrect User ID or password for this role.")
    return {"token": res[0], **res[1]}


@app.get("/api/me")
def me(u=Depends(current)):
    return {"name": u["name"], "role": u["role"]}


@app.post("/api/logout")
def logout(u=Depends(current)):
    auth.logout(u["token"])
    return {"ok": True}


class StateIn(BaseModel):
    version: int = Field(ge=0)
    data: dict


@app.get("/api/state")
def get_state(u=Depends(current)):
    data, version = STORE["s"].get(KEY)
    return {"version": version, "data": data}


@app.put("/api/state")
def put_state(b: StateIn, u=Depends(current)):
    if u["role"] == "crc":
        raise HTTPException(403, "CRC officers have view-only access.")
    d = b.data
    if not all(isinstance(d.get(k), list) for k in ("S", "T", "AUD", "NH")) or not isinstance(d.get("MK", {}), dict):
        raise HTTPException(400, "Records are not in the expected format.")
    if len(d["S"]) > 5000 or len(d["T"]) > 20000 or len(d["AUD"]) > 1000 or len(d["NH"]) > 1000:
        raise HTTPException(400, "Too many records.")
    if len(json.dumps(d)) > MAX_STATE:
        raise HTTPException(413, "Records are too large.")
    v = STORE["s"].put(KEY, d, b.version)
    if v is None:
        raise HTTPException(409, "Someone else saved changes first. Reload to see the latest records.")
    return {"version": v}


@app.delete("/api/state")
def reset_state(u=Depends(current)):
    if u["role"] != "principal":
        raise HTTPException(403, "Only the principal can reset the records.")
    STORE["s"].reset(KEY)
    return {"ok": True}


@app.get("/model/status")
def status(u=Depends(current)):
    s = STATE["m"]
    return {"trained": True, "model_type": s["evaluation"]["selected_label"], "trained_at": s["trained_at"],
            "feature_count": len(ml.FEATURES), "rows": s["rows"], "data_source": s["data_source"]}


@app.get("/model/evaluation")
def evaluation(u=Depends(current)):
    return STATE["m"]["evaluation"]


@app.post("/model/train")
def train(file: UploadFile = File(...), u=Depends(current)):
    if u["role"] == "crc":
        raise HTTPException(403, "CRC officers have view-only access.")
    raw = file.file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(400, "File is larger than 10 MB.")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception:
        raise HTTPException(400, "Could not read the file as CSV.")
    missing = [c for c in ml.FEATURES + [ml.TARGET] if c not in df.columns]
    if missing:
        raise HTTPException(400, "Missing columns: " + ", ".join(missing))
    try:
        df = df[ml.FEATURES + [ml.TARGET]].apply(pd.to_numeric)
    except (ValueError, TypeError):
        raise HTTPException(400, "Every column must contain numbers only.")
    if df.isna().any().any():
        raise HTTPException(400, "The CSV has empty values. Clean or remove those rows first.")
    flags = [c for c in ml.FEATURES if c not in ml.NUMERIC]
    if not all(set(df[c].unique()) <= {0, 1} for c in flags):
        raise HTTPException(400, "Yes/no columns must contain only 0 and 1.")
    if not df[["attendance_pct", "marks_latest_pct"]].apply(lambda c: c.between(0, 100)).all().all():
        raise HTTPException(400, "Attendance and marks must be between 0 and 100.")
    if (df[["consecutive_absences", "attendance_drop_points"]] < 0).any().any():
        raise HTTPException(400, "Consecutive absences and attendance drop must not be negative.")
    if not set(df[ml.TARGET].unique()) <= {0, 1}:
        raise HTTPException(400, f"{ml.TARGET} must contain only 0 and 1.")
    y = df[ml.TARGET].astype(int)
    if len(df) < 200 or y.sum() < 20 or (1 - y).sum() < 20:
        raise HTTPException(400, "Need at least 200 rows with 20 or more examples of each outcome.")
    try:
        STATE["m"] = ml.train_and_evaluate(df, "Uploaded file: " + (file.filename or "training.csv")[:80])
    except Exception as e:
        raise HTTPException(500, "Training failed: " + str(e)[:160])
    joblib.dump(STATE["m"], DATA / "model.joblib")
    ev = STATE["m"]["evaluation"]
    sel = next(r for r in ev["models"] if r["selected"])
    return {"rows": ev["rows"], "metrics": sel["holdout"], "selected": ev["selected"],
            "selected_label": ev["selected_label"], "flag_threshold": ev["flag_threshold"],
            "comparison": {r["key"]: r["holdout"] for r in ev["models"]}}


@app.get("/model/sample.csv")
def sample(u=Depends(current)):
    csv = ml.synthetic_dataset(1500, seed=11).to_csv(index=False)
    return Response(csv, media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=schoolsaathi_sample_training_data.csv"})


@app.post("/model/predict")
def predict(s: Student, u=Depends(current)):
    st = STATE["m"]
    x = pd.DataFrame([[getattr(s, f) for f in ml.FEATURES]], columns=ml.FEATURES)
    p = float(ml.proba(st, x)[0])
    vals, unit = ml.contributions(st, x)
    order = np.argsort(-np.abs(vals[0]))
    b = band(p)
    msg = {"High": "Prioritise a supportive teacher review and a conversation with the family.",
           "Medium": "Keep watching and check in with the student and guardian this month.",
           "Low": "No extra action suggested by the model. Continue routine monitoring."}[b]
    return {"score": round(p, 3), "band": b, "message": msg,
            "model_version": f"{ml.ML_MODELS[st['selected']]} {st['trained_at']}", "flag_threshold": st["flag_threshold"], "data_source": st["data_source"],
            "explain_method": f"{ml.ML_MODELS[st['selected']]} contributions, {unit}",
            "explanation": [{"feature": ml.FEATURES[i], "label": f"{ml.LABELS[ml.FEATURES[i]]}: {x.iloc[0, i]:g}",
                             "impact": round(float(vals[0][i]), 3)} for i in order]}


@app.post("/model/predict_batch")
def predict_batch(b: Batch, u=Depends(current)):
    if not b.students:
        return {"results": []}
    x = pd.DataFrame([[getattr(s, f) for f in ml.FEATURES] for s in b.students], columns=ml.FEATURES)
    p = ml.proba(STATE["m"], x)
    return {"results": [{"id": s.id, "score": round(float(v), 3), "band": band(v)} for s, v in zip(b.students, p)],
            "model": ml.ML_MODELS[STATE["m"]["selected"]]}


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")
