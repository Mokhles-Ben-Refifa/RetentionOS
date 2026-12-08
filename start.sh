#!/bin/sh
set -e

# Seed the database (SQLite or PostgreSQL) if the customers table is empty
if python - <<'PY'
import sys
from database import Customer, SessionLocal, init_db
init_db()
with SessionLocal() as s:
    sys.exit(0 if s.query(Customer).first() is None else 1)
PY
then
    echo "Database is empty; seeding customers and support tickets..."
    python data/prepare_dataset.py
fi

# Train churn + survival LTV models if missing
if [ ! -f /app/ml_engine/artifacts/survival_ltv.joblib ]; then
    python ml_engine/train_models.py
fi

# Build the semi-synthetic uplift benchmark + uplift model if missing
if [ ! -f /app/ml_engine/artifacts/uplift_model.joblib ]; then
    python ml_engine/uplift_simulation.py
fi

# Serve unified FastAPI + React SPA on PORT (default 7860 for HF Spaces)
exec uvicorn api.main:app --host 0.0.0.0 --port "${PORT:-7860}"
