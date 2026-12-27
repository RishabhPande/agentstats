"""Rebuild the sample files used by the CLI examples in the README.

    python examples/make_samples.py

Source: reproduce/kth/kth_runs.csv (ASSERT-KTH/agentic-evals-artifacts, CC-BY-4.0).
runs.csv is a subset: three r2e-gym configurations with close scores, their first
five runs, renamed for typing. pilot.csv is the first three of those runs.
leaderboard.json is the mean score (percent) of all twelve configurations.
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
NAMES = {
    "r2e-gym-mistral_devstral-2512__temp0": "devstral-temp0",
    "r2e-gym-mistral_devstral-2512": "devstral",
    "r2e-gym-agentica-org__DeepSWE-preview": "deepswe",
}

df = pd.read_csv(HERE.parent / "reproduce" / "kth" / "kth_runs.csv")

sub = df[df.agent.isin(NAMES)].assign(agent=lambda d: d.agent.map(NAMES))
runs = sorted(sub.run.unique())
sample = sub[sub.run.isin(runs[:5])].sort_values(["agent", "run", "task"])
sample.to_csv(HERE / "runs.csv", index=False)
sample[sample.run.isin(runs[:3])].to_csv(HERE / "pilot.csv", index=False)

scores = (100 * df.groupby("agent").success.mean()).sort_values(ascending=False)
(HERE / "leaderboard.json").write_text(json.dumps(scores.round(2).to_dict(), indent=2) + "\n")
