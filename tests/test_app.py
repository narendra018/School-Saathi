"""Run with:  pytest -q   (from the project folder)"""
import os
import tempfile

os.environ["SCHOOLSAATHI_DATA"] = tempfile.mkdtemp()
from fastapi.testclient import TestClient  # noqa: E402

from server import ml  # noqa: E402
from server.main import app  # noqa: E402

HI = dict(attendance_pct=60, consecutive_absences=8, attendance_drop_points=25, marks_latest_pct=35,
          grades_declining=1, financial_support_needed=1, migration_barrier=0, engagement_concern=1,
          health_or_distance_barrier=0, three_month_attendance_decline=1, weekday_absence_pattern=0)


def signin(c, user, pw, role):
    return c.post("/api/login", json={"username": user, "password": pw, "role": role})


def test_everything():
    with TestClient(app) as c:
        assert c.get("/").status_code == 200
        assert c.get("/model/status").status_code == 401            # needs sign-in
        assert signin(c, "hetal.shah", "wrong", "teacher").status_code == 401
        assert signin(c, "hetal.shah", "Teacher@2026", "principal").status_code == 401  # wrong role
        r = signin(c, "hetal.shah", "Teacher@2026", "teacher")
        assert r.status_code == 200
        h = {"Authorization": "Bearer " + r.json()["token"]}
        assert c.get("/api/me", headers=h).json()["role"] == "teacher"

        ev = c.get("/model/evaluation", headers=h).json()
        keys = [m["key"] for m in ev["models"]]
        assert keys == ["rule_based", "logistic_regression", "gradient_boosting", "random_forest"]
        assert sum(m["selected"] for m in ev["models"]) == 1
        assert all(0.5 < m["holdout"]["roc_auc"] <= 1 for m in ev["models"])

        p = c.post("/model/predict", json=HI, headers=h).json()
        assert p["band"] == "High" and p["explanation"][0]["impact"] > 0
        assert c.post("/model/predict", json=dict(HI, attendance_pct=150), headers=h).status_code == 422
        b = c.post("/model/predict_batch", json={"students": [dict(HI, id="A"), dict(HI, id="B", attendance_pct=95,
                   consecutive_absences=0, attendance_drop_points=0, marks_latest_pct=80, grades_declining=0,
                   financial_support_needed=0, engagement_concern=0, three_month_attendance_decline=0)]}, headers=h).json()
        assert b["results"][0]["score"] > b["results"][1]["score"]

        csv = ml.synthetic_dataset(800, seed=3).to_csv(index=False).encode()
        assert c.post("/model/train", files={"file": ("d.csv", csv)}, headers=h).status_code == 200
        assert "Uploaded file" in c.get("/model/status", headers=h).json()["data_source"]
        assert c.post("/model/train", files={"file": ("x.csv", b"a,b\n1,2\n")}, headers=h).status_code == 400

        sample = c.get("/model/sample.csv", headers=h)
        assert sample.status_code == 200 and sample.text.startswith("attendance_pct")
        text = sample.text.splitlines()
        bad = "\n".join(text[:300] + [text[301].replace(text[301].split(",")[0], "abc", 1)]).encode()
        r = c.post("/model/train", files={"file": ("b.csv", bad)}, headers=h)
        assert r.status_code == 400 and "numbers" in r.json()["detail"]
        flags = "\n".join([text[0]] + [ln.replace(ln.split(",")[4], "7", 1) for ln in text[1:300]]).encode()
        assert c.post("/model/train", files={"file": ("f.csv", flags)}, headers=h).status_code == 400
        assert "data_source" in p and p["flag_threshold"] > 0

        # shared records: save, conflict detection, role limits
        st = c.get("/api/state", headers=h).json()
        assert st == {"version": 0, "data": None}
        rec = {"S": [{"id": "SS-1"}], "T": [], "AUD": [{"what": "x"}], "NH": [], "MK": {}}
        assert c.put("/api/state", json={"version": 0, "data": rec}, headers=h).json()["version"] == 1
        assert c.put("/api/state", json={"version": 0, "data": rec}, headers=h).status_code == 409   # stale
        assert c.put("/api/state", json={"version": 1, "data": {"S": "bad"}}, headers=h).status_code == 400
        assert c.get("/api/state", headers=h).json()["data"]["S"][0]["id"] == "SS-1"
        assert c.delete("/api/state", headers=h).status_code == 403                                    # teacher cannot reset

        crc = signin(c, "crc.joshi", "Crc@2026", "crc").json()["token"]
        assert c.post("/model/train", files={"file": ("d.csv", csv)}, headers={"Authorization": "Bearer " + crc}).status_code == 403
        assert c.put("/api/state", json={"version": 1, "data": rec}, headers={"Authorization": "Bearer " + crc}).status_code == 403
        assert c.get("/api/state", headers={"Authorization": "Bearer " + crc}).status_code == 200
        pr = signin(c, "principal", "Principal@2026", "principal")
        assert pr.status_code == 200
        assert c.delete("/api/state", headers={"Authorization": "Bearer " + pr.json()["token"]}).status_code == 200
        assert c.get("/api/state", headers=h).json()["data"] is None
        c.post("/api/logout", headers=h)
        assert c.get("/api/me", headers=h).status_code == 401

        for _ in range(5):
            signin(c, "principal", "bad", "principal")
        assert signin(c, "principal", "Principal@2026", "principal").status_code == 429  # locked out


def test_every_model_explains():
    st = ml.train_and_evaluate(ml.synthetic_dataset(600, seed=1), "test")
    import pandas as pd
    x = pd.DataFrame([[HI[f] for f in ml.FEATURES]], columns=ml.FEATURES)
    for key in ml.ML_MODELS:
        st["selected"] = key
        vals, unit = ml.contributions(st, x)
        assert vals.shape == (1, len(ml.FEATURES)), key
        assert 0 <= ml.proba(st, x)[0] <= 1
