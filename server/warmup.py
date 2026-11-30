"""Train the demo model once at build time so the website starts instantly."""
import os

os.environ.pop("SCHOOLSAATHI_FAST", None)  # full tuning at build time

from pathlib import Path  # noqa: E402

import joblib  # noqa: E402

from . import ml  # noqa: E402

DATA = Path(os.environ.get("SCHOOLSAATHI_DATA", Path(__file__).resolve().parent.parent / "data"))
DATA.mkdir(parents=True, exist_ok=True)
path = DATA / "model.joblib"
if not path.exists():
    joblib.dump(ml.train_and_evaluate(ml.synthetic_dataset(), "SYNTHETIC demo data (for testing only)"), path)
    print("Demo model trained:", path)
