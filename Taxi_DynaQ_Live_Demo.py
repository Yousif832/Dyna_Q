"""Rebuild ONLY the missing trained Taxi-v3 Dyna-Q checkpoint.

Run once in PyCharm from the same folder as Final_DynaQ_TaxiV3_Yousif.py.
Requires Gymnasium 1.2.1 and PyTorch in the chosen interpreter.
This re-trains planning=5, seed=42 and does NOT run the 9-experiment study.
It is a NEW checkpoint generated on the user's machine; it is not an archived
copy of the model from the previous run.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
MAIN_FILE = HERE / "Final_DynaQ_TaxiV3_Yousif.py"
CHECKPOINT = HERE / "qtable_plan5_seed42.pth"


def main() -> None:
    if CHECKPOINT.is_file():
        try:
            data = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
            table = data["q_table"] if isinstance(data, dict) else data
            if isinstance(table, torch.Tensor) and tuple(table.shape) == (500, 6):
                print(f"Checkpoint ALREADY EXISTS: {CHECKPOINT}")
                print("No retraining was done. Run Taxi_DynaQ_Live_Demo.py next.")
                return
        except Exception:
            print("An existing checkpoint could not be read; rebuilding it.")

    if not MAIN_FILE.is_file():
        raise FileNotFoundError(
            f"Missing training source: {MAIN_FILE}. Extract the entire ZIP folder."
        )

    spec = importlib.util.spec_from_file_location("original_taxi_dyna_q", MAIN_FILE)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the original training source.")
    training_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(training_module)

    if training_module.MODE != "final":
        raise RuntimeError(
            "Set MODE = 'final' in Final_DynaQ_TaxiV3_Yousif.py before rebuilding."
        )

    print("=== REBUILDING ONLY ONE SAVED DYNA-Q MODEL ===", flush=True)
    print("Environment: Taxi-v3; planning=5; seed=42", flush=True)
    print("This is a fresh re-training, not a copy of the previously lost checkpoint.", flush=True)
    q_table, rewards, successes, steps, train_info = training_module.train_dyna_q(
        planning_steps=5, seed=42
    )
    evaluation, _ = training_module.evaluate_agent(q_table, seed=42)

    saved = {
        "q_table": q_table.detach().cpu().clone(),
        "planning_steps": 5,
        "seed": 42,
        "training_episodes": training_module.TRAIN_EPISODES,
        "environment": "Taxi-v3",
    }
    torch.save(saved, CHECKPOINT)

    report = {
        "note": "New checkpoint regenerated from the original source; not the archived prior checkpoint",
        "checkpoint_path": str(CHECKPOINT),
        "planning_steps": 5,
        "training_seed": 42,
        "training_episodes": training_module.TRAIN_EPISODES,
        "evaluation_episodes": training_module.EVAL_EPISODES,
        "train_info": train_info,
        "evaluation": evaluation,
    }
    (HERE / "REGENERATED_CHECKPOINT_RESULTS.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nCHECKPOINT CREATED:", CHECKPOINT, flush=True)
    print("Evaluation success:", round(evaluation["evaluation_success_pct"], 2), "%", flush=True)
    print("Evaluation average reward:", round(evaluation["evaluation_avg_reward"], 2), flush=True)
    print("Next: run Taxi_DynaQ_Live_Demo.py in the same folder.", flush=True)


if __name__ == "__main__":
    main()
