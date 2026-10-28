import json
import os
import sys
import time
from datetime import datetime, timezone
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import EpiKD_Experiment

config = {
    "PRESET": "pilot",
    "MODE": "real",
    "SPATIAL": "on",
    "MODELS": ["kda"],
    "SEEDS": [17],
    "EPOCHS": 1,
    "PATIENCE": 1,
    "BATCH_SIZE": 16,
    "MAX_TRAIN_WINDOWS": 256,
    "MAX_EVAL_WINDOWS": 64,
    "RUN_TUNING": False,
    "RUN_ROLLING_VAL": False,
    "RUN_SAMPLE_EFFICIENCY": False,
    "RUN_BOOTSTRAP": False,
    "RUN_TESTS": True,
    "OUTPUT_DIR": os.path.abspath("outputs_epikd_smoke_20261027_223907"),
}
print("smoke_start_utc=" + datetime.now(timezone.utc).isoformat(), flush=True)
print("explicit_overrides=" + json.dumps(config, sort_keys=True), flush=True)
started = time.monotonic()
try:
    EpiKD_Experiment.run_pipeline(config)
finally:
    print(f"smoke_invocation_elapsed_sec={time.monotonic() - started:.3f}", flush=True)
print("smoke_complete=true", flush=True)
