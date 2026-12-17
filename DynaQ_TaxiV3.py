"""
FINAL REINFORCEMENT LEARNING PROJECT
------------------------------------
Title: Combining Experiential Learning and Planning to Improve Taxi Decision-Making
Student: Yousif Ya'asoob Jasim
Assigned environment: Gymnasium Taxi-v3
Assigned algorithm: Tabular Dyna-Q (implemented here, not imported)

University requirements:
  * Python and Gymnasium Taxi-v3
  * PyTorch tensors for Q-value storage and Bellman Q-value updates
  * Direct learning, model learning, and Dyna-Q planning
  * Train and evaluate the agent
  * Plot cumulative rewards and discuss convergence and computational costs

Run in PyCharm: Right-click this file > Run.
Requires: gymnasium==1.2.1, torch, matplotlib

Set MODE to 'test' for a quick installation/logic check.
Set MODE to 'final' for the actual experiments and report evidence.
No pre-implemented reinforcement learning algorithm is used.
"""

# ================================================================
# SECTION 1: LIBRARIES AND EXPERIMENT SETTINGS
# ================================================================
import csv
import json
import random
import statistics
import time
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import torch

import matplotlib
matplotlib.use("Agg")  # Save figures as PNG; do not block the program.
import matplotlib.pyplot as plt

# "test" = quick smoke test.  "final" = full academic experiment.
MODE = "final"

ENV_ID = "Taxi-v3"  # DO NOT change: this exact environment was assigned.
ALPHA = 0.10       # Q-learning step size
GAMMA = 0.95       # Discount factor
EPSILON_START = 1.00
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995
WINDOW = 100       # Window for learning curves and training convergence

if MODE == "test":
    TRAIN_EPISODES = 40
    EVAL_EPISODES = 10
    PLANNING_VALUES = (5,)
    RANDOM_SEEDS = (42,)
    PRINT_EVERY = 10
elif MODE == "final":
    TRAIN_EPISODES = 1200
    EVAL_EPISODES = 100
    PLANNING_VALUES = (0, 5, 20)
    RANDOM_SEEDS = (42, 123, 2026)
    PRINT_EVERY = 100
else:
    raise ValueError("MODE must be 'test' or 'final'.")

# PyTorch on CPU: tiny tensor updates generally do better with one thread.
torch.set_num_threads(1)

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / f"DynaQ_{MODE}_Results_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

# Keep exactly the environment specified in the assignment.
if gym.__version__ != "1.2.1":
    print(
        f"WARNING: Gymnasium {gym.__version__} is installed. "
        "Taxi-v3 was verified with 1.2.1. "
        'If necessary: python -m pip install "gymnasium==1.2.1"',
        flush=True,
    )

config = {
    "project": "Combining Experiential Learning and Planning to Improve Taxi Decision-Making",
    "environment": ENV_ID,
    "algorithm": "Tabular Dyna-Q (from scratch)",
    "mode": MODE,
    "training_episodes": TRAIN_EPISODES,
    "evaluation_episodes": EVAL_EPISODES,
    "planning_values": list(PLANNING_VALUES),
    "random_seeds": list(RANDOM_SEEDS),
    "alpha": ALPHA,
    "gamma": GAMMA,
    "epsilon_start": EPSILON_START,
    "epsilon_min": EPSILON_MIN,
    "epsilon_decay": EPSILON_DECAY,
    "moving_average_window": WINDOW,
    "gymnasium_version": gym.__version__,
    "pytorch_version": torch.__version__,
    "action_masking_used": False,
}
(OUTPUT_DIR / "experiment_settings.json").write_text(
    json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
)


# ================================================================
# SECTION 2: REUSABLE HELPERS
# ================================================================
def make_taxi(render_mode=None):
    """Use only the professor-assigned environment, never Taxi-v4."""
    try:
        env = gym.make(ENV_ID, render_mode=render_mode)
    except Exception as exc:
        raise RuntimeError(
            'Could not create Taxi-v3. In PyCharm Terminal run: '
            'python -m pip install "gymnasium==1.2.1"'
        ) from exc
    if env.observation_space.n != 500 or env.action_space.n != 6:
        env.close()
        raise RuntimeError("Unexpected Taxi-v3 observation/action space.")
    return env


def write_csv(path, rows, headers):
    """Write standard CSV without needing pandas or Excel."""
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def rolling_mean(values, window=WINDOW):
    """Average up to the last 100 episodes for each data point."""
    result = []
    running_sum = 0.0
    for i, value in enumerate(values):
        running_sum += float(value)
        if i >= window:
            running_sum -= float(values[i - window])
        result.append(running_sum / min(i + 1, window))
    return result


def mean_and_sample_sd(values):
    return (
        statistics.mean(values),
        statistics.stdev(values) if len(values) >= 2 else 0.0,
    )


# ================================================================
# SECTION 3: EPSILON-GREEDY POLICY (EXPLORATION + EXPLOITATION)
# ================================================================
def select_action(q_table, state, epsilon, action_space, policy_rng):
    if policy_rng.random() < epsilon:
        return action_space.sample()   # Explore.

    # Use PyTorch to find the best actions, and break ties randomly.
    with torch.no_grad():
        q_values = q_table[state]
        best_actions = torch.where(q_values == q_values.max())[0].tolist()
    return policy_rng.choice(best_actions)  # Exploit.


# ================================================================
# SECTION 4: BELLMAN Q-VALUE UPDATE USING PYTORCH TENSORS
# ================================================================
def q_learning_update(q_table, state, action, reward, next_state, terminated):
    """Q(s,a) <- Q(s,a) + alpha * [r + gamma * max Q(s',.) - Q(s,a)].

    Gymnasium distinguishes a true terminal state from the 200-step time limit.
    Bootstrap from next_state on truncation; do not bootstrap after termination.
    """
    with torch.no_grad():
        reward_tensor = torch.tensor(float(reward), dtype=torch.float32)
        if terminated:
            target = reward_tensor
        else:
            target = reward_tensor + GAMMA * torch.max(q_table[next_state])
        prediction = q_table[state, action]
        q_table[state, action] = prediction + ALPHA * (target - prediction)


# ================================================================
# SECTION 5: DYNA-Q: REAL LEARNING + MODEL LEARNING + PLANNING
# ================================================================
def train_dyna_q(planning_steps, seed):
    """Train a NEW agent/Q-table/model from scratch for every comparison run."""
    env = make_taxi()
    env.action_space.seed(seed + 10)
    policy_rng = random.Random(seed + 20)
    planning_rng = random.Random(seed + 30)

    # 500 states x 6 actions, stored in PyTorch (required by the professor).
    q_table = torch.zeros((500, 6), dtype=torch.float32)

    # This model is learned ONLY from actual interaction data.
    # (state, action) -> (reward, next_state, truly_terminated)
    learned_model = {}
    visited_state_actions = []

    rewards = []
    successes = []
    episode_lengths = []
    epsilon = EPSILON_START
    real_updates = 0
    planning_updates = 0
    start = time.perf_counter()

    try:
        for episode in range(1, TRAIN_EPISODES + 1):
            # Reproducible environment RNG; don't reset to the same state every episode.
            state, info = env.reset(seed=seed if episode == 1 else None)
            done = False
            total_reward = 0.0
            steps = 0
            delivered = False

            while not done:
                # A. Interact with REAL Taxi-v3 environment.
                action = select_action(
                    q_table, state, epsilon, env.action_space, policy_rng
                )
                next_state, reward, terminated, truncated, info = env.step(action)

                # B. Learn DIRECTLY from the real transition.
                q_learning_update(
                    q_table, state, action, reward, next_state, terminated
                )
                real_updates += 1

                # C. LEARN THE MODEL of observed transitions.
                # At planning=0, skip modeling: this is a pure Q-learning baseline.
                if planning_steps > 0:
                    pair = (state, action)
                    if pair not in learned_model:
                        visited_state_actions.append(pair)
                    learned_model[pair] = (
                        float(reward), int(next_state), bool(terminated)
                    )

                    # D. PLAN: sample prior observed transitions and apply
                    # the SAME PyTorch Bellman update to simulated experience.
                    for _ in range(planning_steps):
                        plan_state, plan_action = planning_rng.choice(
                            visited_state_actions
                        )
                        plan_reward, plan_next_state, plan_terminated = learned_model[
                            (plan_state, plan_action)
                        ]
                        q_learning_update(
                            q_table, plan_state, plan_action,
                            plan_reward, plan_next_state, plan_terminated
                        )
                        planning_updates += 1

                total_reward += float(reward)
                steps += 1
                delivered = bool(terminated)
                done = terminated or truncated
                state = next_state

            rewards.append(total_reward)
            successes.append(int(delivered))
            episode_lengths.append(steps)
            epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)

            if episode % PRINT_EVERY == 0 or episode == TRAIN_EPISODES:
                last_rewards = rewards[-WINDOW:]
                last_successes = successes[-WINDOW:]
                elapsed = time.perf_counter() - start
                print(
                    f"Plan={planning_steps:2d} | Seed={seed:4d} | "
                    f"Episode {episode:4d}/{TRAIN_EPISODES} | "
                    f"MeanReward(100)={statistics.mean(last_rewards):8.2f} | "
                    f"Success(100)={100 * statistics.mean(last_successes):5.1f}% | "
                    f"Time={elapsed:6.1f}s",
                    flush=True,
                )
    finally:
        env.close()

    train_seconds = time.perf_counter() - start

    # Defined convergence indicator: first 100-episode trailing window
    # with at least 95% successful deliveries (training policy still explores).
    convergence_episode = None
    for i in range(WINDOW - 1, len(successes)):
        if sum(successes[i - WINDOW + 1:i + 1]) / WINDOW >= 0.95:
            convergence_episode = i + 1
            break

    training_info = {
        "last100_avg_reward": statistics.mean(rewards[-WINDOW:]),
        "last100_success_pct": 100 * statistics.mean(successes[-WINDOW:]),
        "training_seconds": train_seconds,
        "model_entries": len(learned_model),
        "real_q_updates": real_updates,
        "planning_q_updates": planning_updates,
        "first_episode_training_success95_window100": convergence_episode,
    }
    return q_table, rewards, successes, episode_lengths, training_info


# ================================================================
# SECTION 6: UNSEEN EPISODES FOR INDEPENDENT EVALUATION
# ================================================================
def evaluate_agent(q_table, seed):
    """Deterministic greedy policy; no learning or exploration during testing."""
    env = make_taxi()
    results = []
    start = time.perf_counter()
    try:
        for i in range(EVAL_EPISODES):
            state, info = env.reset(seed=100_000 + i)  # Same test states for all runs.
            done = False
            reward_sum = 0.0
            steps = 0
            success = False
            while not done:
                with torch.no_grad():
                    action = int(torch.argmax(q_table[state]).item())
                state, reward, terminated, truncated, info = env.step(action)
                reward_sum += float(reward)
                steps += 1
                success = bool(terminated)
                done = terminated or truncated
            results.append({
                "evaluation_episode": i + 1,
                "reward": reward_sum,
                "success": int(success),
                "steps": steps,
            })
    finally:
        env.close()
    evaluation_seconds = time.perf_counter() - start
    return {
        "evaluation_avg_reward": statistics.mean(r["reward"] for r in results),
        "evaluation_success_pct": 100 * statistics.mean(r["success"] for r in results),
        "evaluation_avg_steps": statistics.mean(r["steps"] for r in results),
        "evaluation_seconds": evaluation_seconds,
    }, results


# ================================================================
# SECTION 7: SAVE FIGURES FOR POWERPOINT AND THE FINAL REPORT
# ================================================================
def create_charts(curves_by_planning, per_run_rows, aggregate_rows):
    # Mean +/- sample standard deviation across independent seeds.
    plt.figure(figsize=(11, 6))
    for n in PLANNING_VALUES:
        curves = curves_by_planning[n]
        curves_tensor = torch.tensor(curves, dtype=torch.float64)
        means = curves_tensor.mean(dim=0).numpy()
        label = "Q-Learning (0 planning)" if n == 0 else f"Dyna-Q ({n} planning)"
        line, = plt.plot(range(1, TRAIN_EPISODES + 1), means, label=label)
        if len(curves) > 1:
            stds = curves_tensor.std(dim=0, unbiased=True).numpy()
            plt.fill_between(
                range(1, TRAIN_EPISODES + 1),
                means - stds,
                means + stds,
                color=line.get_color(), alpha=0.13
            )
    plt.title("Taxi-v3: Dyna-Q Planning vs. Q-Learning Baseline")
    plt.xlabel("Training Episode")
    plt.ylabel("Last-100-Episode Moving Average Reward")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "learning_curves_comparison.png", dpi=200)
    plt.close()

    # Evaluation success and wall-clock training time for each planning setting.
    names = ["Q-Learning (0)" if p == 0 else f"Dyna-Q ({p})"
             for p in PLANNING_VALUES]
    success_means = [r["evaluation_success_pct_mean"] for r in aggregate_rows]
    success_sds = [r["evaluation_success_pct_sd"] for r in aggregate_rows]
    plt.figure(figsize=(9, 5))
    plt.bar(names, success_means, yerr=success_sds, capsize=4)
    plt.title("Independent Evaluation: Successful Taxi Deliveries")
    plt.ylabel("Success Rate (%)")
    plt.ylim(0, 105)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "evaluation_success_comparison.png", dpi=200)
    plt.close()

    training_means = [r["training_seconds_mean"] for r in aggregate_rows]
    training_sds = [r["training_seconds_sd"] for r in aggregate_rows]
    plt.figure(figsize=(9, 5))
    plt.bar(names, training_means, yerr=training_sds, capsize=4)
    plt.title("Computational Cost of Planning")
    plt.ylabel("Training Time (seconds)")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "training_time_comparison.png", dpi=200)
    plt.close()


# ================================================================
# SECTION 8: SAVE ONE REAL TAXI POLICY DEMONSTRATION
# ================================================================
def create_taxi_demo(q_table, max_steps=30):
    """Useful evidence during the in-class presentation (not prerecorded)."""
    env = make_taxi(render_mode="ansi")
    action_labels = ["South", "North", "East", "West", "Pickup", "Dropoff"]
    lines = ["DEMO: Greedy policy from the trained Dyna-Q agent (planning=5)."]
    try:
        state, info = env.reset(seed=100_000)
        lines.append(f"Initial state: {state}")
        lines.append(str(env.render()))
        for step in range(1, max_steps + 1):
            action = int(torch.argmax(q_table[state]).item())
            next_state, reward, terminated, truncated, info = env.step(action)
            lines.append(
                f"Step {step:02d}: {action_labels[action]} "
                f"({action}), reward={reward}, state={state}->{next_state}"
            )
            lines.append(str(env.render()))
            state = next_state
            if terminated or truncated:
                lines.append(f"Result: {'SUCCESS' if terminated else 'TIME LIMIT'}")
                break
        else:
            lines.append(f"Demonstration stopped after {max_steps} steps (not a success claim).")
    except Exception as exc:
        lines.append(f"ANSI demo was unavailable: {type(exc).__name__}: {exc}")
    finally:
        env.close()
    (OUTPUT_DIR / "taxi_policy_demo.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )


# ================================================================
# SECTION 9: MAIN EXPERIMENT LOOP AND RESULTS
# ================================================================
def main():
    print("\n=== FINAL PROJECT: TAXI-v3 / TABULAR DYNA-Q ===", flush=True)
    print("Mode:", MODE, "| Gymnasium:", gym.__version__,
          "| PyTorch:", torch.__version__, flush=True)
    print("Training episodes per run:", TRAIN_EPISODES, flush=True)
    print("Evaluation episodes per run:", EVAL_EPISODES, flush=True)
    print("Planning values:", PLANNING_VALUES, "| Seeds:", RANDOM_SEEDS, flush=True)
    print("Results folder:", OUTPUT_DIR, flush=True)
    if MODE == "test":
        print("TEST MODE: Do not use these short-run results as final evidence.", flush=True)

    per_run_rows = []
    curves_by_planning = {p: [] for p in PLANNING_VALUES}
    q_table_for_demo = None
    summary_columns = [
        "planning_steps", "seed", "training_episodes", "evaluation_episodes",
        "last100_avg_reward", "last100_success_pct",
        "first_episode_training_success95_window100", "evaluation_avg_reward",
        "evaluation_success_pct", "evaluation_avg_steps", "training_seconds",
        "evaluation_seconds", "model_entries", "real_q_updates", "planning_q_updates"
    ]

    total_runs = len(PLANNING_VALUES) * len(RANDOM_SEEDS)
    completed = 0
    total_start = time.perf_counter()

    for planning in PLANNING_VALUES:
        for seed in RANDOM_SEEDS:
            completed += 1
            print(f"\n--- Run {completed}/{total_runs} | planning={planning}, seed={seed} ---",
                  flush=True)
            q_table, rewards, successes, steps, train_info = train_dyna_q(planning, seed)
            eval_info, eval_episode_rows = evaluate_agent(q_table, seed)

            # A separate file for every seed/setting: results never get mixed up.
            file_prefix = f"plan{planning}_seed{seed}"
            torch.save({
                "q_table": q_table,
                "planning_steps": planning,
                "seed": seed,
                "training_episodes": TRAIN_EPISODES,
                "environment": ENV_ID,
            }, OUTPUT_DIR / f"qtable_{file_prefix}.pth")

            curve = rolling_mean(rewards)
            curves_by_planning[planning].append(curve)
            training_rows = [
                {
                    "episode": i, "reward": rewards[i-1],
                    "success": successes[i-1], "steps": steps[i-1],
                    "moving_avg_reward_100": round(curve[i-1], 4),
                }
                for i in range(1, TRAIN_EPISODES + 1)
            ]
            write_csv(
                OUTPUT_DIR / f"training_{file_prefix}.csv", training_rows,
                ["episode", "reward", "success", "steps", "moving_avg_reward_100"]
            )
            write_csv(
                OUTPUT_DIR / f"evaluation_{file_prefix}.csv", eval_episode_rows,
                ["evaluation_episode", "reward", "success", "steps"]
            )

            row = {
                "planning_steps": planning,
                "seed": seed,
                "training_episodes": TRAIN_EPISODES,
                "evaluation_episodes": EVAL_EPISODES,
                **{
                    k: (round(v, 3) if isinstance(v, float) else v)
                    for k, v in train_info.items()
                },
                **{
                    k: (round(v, 3) if isinstance(v, float) else v)
                    for k, v in eval_info.items()
                },
            }
            per_run_rows.append(row)
            write_csv(OUTPUT_DIR / "per_run_results.csv", per_run_rows, summary_columns)
            print(
                f"RESULT | Plan={planning:2d} Seed={seed:4d} | "
                f"EvalSuccess={row['evaluation_success_pct']:.1f}% | "
                f"EvalReward={row['evaluation_avg_reward']:.2f} | "
                f"Steps={row['evaluation_avg_steps']:.2f} | "
                f"TrainTime={row['training_seconds']:.2f}s",
                flush=True,
            )
            if planning == 5 and seed == RANDOM_SEEDS[0]:
                q_table_for_demo = q_table.clone()

    aggregate_rows = []
    aggregate_metrics = [
        "last100_avg_reward", "last100_success_pct", "evaluation_avg_reward",
        "evaluation_success_pct", "evaluation_avg_steps", "training_seconds",
    ]
    for planning in PLANNING_VALUES:
        subset = [r for r in per_run_rows if r["planning_steps"] == planning]
        aggregate = {"planning_steps": planning, "number_of_seeds": len(subset)}
        for key in aggregate_metrics:
            avg, sd = mean_and_sample_sd([float(r[key]) for r in subset])
            aggregate[f"{key}_mean"] = round(avg, 3)
            aggregate[f"{key}_sd"] = round(sd, 3)
        aggregate_rows.append(aggregate)

    aggregate_columns = list(aggregate_rows[0])
    write_csv(OUTPUT_DIR / "aggregate_summary.csv", aggregate_rows, aggregate_columns)
    create_charts(curves_by_planning, per_run_rows, aggregate_rows)

    if q_table_for_demo is not None:
        create_taxi_demo(q_table_for_demo)

    total_seconds = time.perf_counter() - total_start
    print("\n========== SUMMARY: MEAN +/- SAMPLE SD ACROSS SEEDS ==========", flush=True)
    for r in aggregate_rows:
        print(
            f"Planning={r['planning_steps']:2d} | "
            f"EvalSuccess={r['evaluation_success_pct_mean']:.1f} +/- "
            f"{r['evaluation_success_pct_sd']:.1f}% | "
            f"EvalReward={r['evaluation_avg_reward_mean']:.2f} +/- "
            f"{r['evaluation_avg_reward_sd']:.2f} | "
            f"TrainingTime={r['training_seconds_mean']:.1f}s",
            flush=True,
        )

    report = [
        "FINAL PROJECT: Dyna-Q on Taxi-v3",
        "All values below are EXPERIMENTAL outputs, not predetermined results.",
        "The Dyna-Q agent learns one-step transitions from actual interactions.",
        "Its planning updates reuse previously observed (state, action) transitions.",
        "The planning=0 setting is a Q-Learning baseline for comparison only.",
        "Standard Gymnasium Taxi-v3 is used without action masking.",
        "A new Q-table and model are initialized for every independent run.",
        f"Settings: {json.dumps(config, ensure_ascii=False)}",
        "\nMean and sample standard deviation across independent seeds:",
    ]
    for r in aggregate_rows:
        report.append(json.dumps(r, ensure_ascii=False))
    report += [
        "\nConvergence measure in per_run_results.csv: first episode where "
        "the trailing 100 training episodes reach >=95% delivery success.",
        "Important: training success includes epsilon-greedy exploration; "
        "evaluation uses a greedy policy with no parameter updates.",
        "Limitations: Only 3 random seeds and a finite evaluation set; "
        "differences are descriptive and not a statistical significance claim.",
        "Computational trade-off: larger planning counts perform more Bellman "
        "updates per real environment step and require more CPU time.",
        "Taxi-v3: 500 states, 6 actions; Bellman updates use PyTorch tensors.",
        "No RL algorithm package supplies the agent or planning logic.",
        "References: https://gymnasium.farama.org/v1.2.1/environments/toy_text/taxi/",
        "References: http://incompleteideas.net/book/RLbook2020.pdf (Chapter 8)",
        f"Overall execution time: {total_seconds:.2f} seconds",
    ]
    (OUTPUT_DIR / "experiment_summary.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print("\nALL RUNS FINISHED. Total time:", round(total_seconds, 2), "seconds", flush=True)
    print("Output folder:", OUTPUT_DIR, flush=True)
    print("Open aggregate_summary.csv and learning_curves_comparison.png", flush=True)
    print("Process completed successfully.", flush=True)


if __name__ == "__main__":
    main()
