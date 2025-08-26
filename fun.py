# Survival simulation: "Alone, tied to a tree" under perfectly coordinated infinite armies
#
# This is a simple event-driven Monte Carlo model that estimates time-to-death
# and likely cause of death, given:
# - You are tied and cannot move.
# - Ants, bullet ants, dinosaurs, soldiers, dragons, birds, aliens, big cats cooperate perfectly.
# - Each "army" has a stochastic arrival time and lethality model once engaged.
#
# Notes:
# - This is a *toy* model to "simulate" the scenario, not a physics engine.
# - Parameters are documented and can be adjusted to explore different assumptions.
#
# Outputs:
# 1) A dataframe with per-run results.
# 2) Summary statistics.
# 3) Histogram of time-to-death (minutes).
# 4) Bar chart of cause-of-death frequencies.

import random
from math import inf
from typing import Callable, Dict, Tuple
from dataclasses import dataclass
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')  # Use TkAgg backend for Windows compatibility

# ----------------------------
# Parameterization
# ----------------------------

rng = np.random.default_rng(42)

N_RUNS = 5000  # number of Monte Carlo simulations

# Detection: birds spot you essentially immediately, so all units can be routed in.
# We model *arrival time to your location* as random variables (minutes).
# "Infinite unity/resources" => no friction delays beyond physical arrival variability.


def truncated_normal(mean, sd, low=0.05):
    # Draw a value from Normal(mean, sd) truncated below at low
    x = rng.normal(mean, sd)
    return max(x, low)


def lognormal_minutes(median, sigma):
    # Return a lognormal draw (in minutes) with given median and shape sigma
    # median = exp(mu); so mu = ln(median)
    mu = np.log(median)
    return float(rng.lognormal(mean=mu, sigma=sigma))

# Arrival time models (in minutes)


def arrival_soldiers():
    # Highly mobile + vehicles/drones => very fast
    return truncated_normal(mean=2.0, sd=0.8)


def arrival_aliens():
    # Equivalent or faster than soldiers
    return truncated_normal(mean=1.5, sd=0.6)


def arrival_dragons():
    # Fast flyers
    return truncated_normal(mean=3.0, sd=1.0)


def arrival_birds():
    # Already scouting nearby
    return truncated_normal(mean=1.0, sd=0.4)


def arrival_big_cats():
    # Close-range predators converging
    return truncated_normal(mean=4.0, sd=1.2)


def arrival_dinosaurs():
    # Large, fast over open ground but slightly slower to converge in forests
    return truncated_normal(mean=5.0, sd=1.5)


def arrival_ants():
    # Swarm propagation takes some time
    return truncated_normal(mean=6.0, sd=2.0)


def arrival_bullet_ants():
    # Similar to ants but can be sent directly along trunk
    return truncated_normal(mean=5.0, sd=1.8)

# Lethality models:
# Time from arrival to death if that unit is the first to attempt a kill.
# We assume "perfect unity": the *fastest* lethal path executes.
# Times are stochastic but heavily favor near-instant outcomes for modern/magical units.


def ttd_soldiers_on_arrival():
    # Firearms; near-instant once on scene
    return truncated_normal(mean=0.2, sd=0.05)


def ttd_aliens_on_arrival():
    # Energy weapons or capture; if kill intent: near-instant
    # Allow small chance of "experimentation delay"
    if rng.random() < 0.1:
        return truncated_normal(mean=10.0, sd=3.0)  # experimentation delay
    return truncated_normal(mean=0.15, sd=0.05)


def ttd_dragons_on_arrival():
    # Incineration
    return truncated_normal(mean=0.3, sd=0.1)


def ttd_birds_on_arrival():
    # Birds alone unlikely to kill instantly; they act as spotters
    # If they were forced to kill, assume much slower (and usually pre-empted by others)
    return truncated_normal(mean=30.0, sd=10.0)


def ttd_big_cats_on_arrival():
    # Neck bite / exsanguination
    return truncated_normal(mean=0.7, sd=0.2)


def ttd_dinosaurs_on_arrival():
    # Crush/chomp
    return truncated_normal(mean=0.5, sd=0.2)


def ttd_ants_on_arrival():
    # Toxic shock / anaphylaxis / suffocation; hours
    # Use lognormal to allow long tail
    return lognormal_minutes(median=180.0, sigma=0.6)


def ttd_bullet_ants_on_arrival():
    # Extremely painful; death via shock possible; similar timescale
    return lognormal_minutes(median=120.0, sigma=0.7)


# Register agents
AGENTS = {
    "Aliens": (arrival_aliens, ttd_aliens_on_arrival),
    "Soldiers": (arrival_soldiers, ttd_soldiers_on_arrival),
    "Dragons": (arrival_dragons, ttd_dragons_on_arrival),
    "Big Cats": (arrival_big_cats, ttd_big_cats_on_arrival),
    "Dinosaurs": (arrival_dinosaurs, ttd_dinosaurs_on_arrival),
    "Bullet Ants": (arrival_bullet_ants, ttd_bullet_ants_on_arrival),
    "Ants": (arrival_ants, ttd_ants_on_arrival),
    "Birds": (arrival_birds, ttd_birds_on_arrival),
}

# ----------------------------
# Simulation
# ----------------------------


def simulate_once():
    # For each agent, compute "kill_time" = arrival + time-to-death-on-arrival
    # The agent with the minimum kill_time wins (perfect unity => they let the fastest execute).
    results = {}
    for name, (arr_fun, ttd_fun) in AGENTS.items():
        arr = arr_fun()
        # If an agent is primarily a spotter (Birds), they will be pre-empted by faster killers
        ttd = ttd_fun()
        kill_time = arr + ttd
        results[name] = (arr, ttd, kill_time)
    # Select winner
    winner = min(results.items(), key=lambda kv: kv[1][2])[0]
    arrival, ttd, kill_time = results[winner]
    return winner, arrival, ttd, kill_time, results


records = []
for i in range(N_RUNS):
    w, arr, ttd, kt, detail = simulate_once()
    records.append({
        "run": i+1,
        "cause": w,
        "arrival_min": arr,
        "ttd_after_arrival_min": ttd,
        "time_to_death_min": kt
    })

df = pd.DataFrame(records)

# Save to disk for user download if desired
csv_path = "tied_tree_simulation_results.csv"  # Fixed path for Windows
df.to_csv(csv_path, index=False)

# ----------------------------
# Summary stats
# ----------------------------
summary = df.groupby("cause")["time_to_death_min"].agg(
    ['count', 'mean', 'median', 'min', 'max']).sort_values("count", ascending=False)
overall = {
    "N_RUNS": N_RUNS,
    "mean_time_to_death_min": float(df["time_to_death_min"].mean()),
    "median_time_to_death_min": float(df["time_to_death_min"].median()),
    "fastest_death_min": float(df["time_to_death_min"].min()),
    "slowest_death_min": float(df["time_to_death_min"].max())
}

# Display the dataframe interactively (first 200 rows to avoid overload)
# Removed problematic import - just print the dataframe instead
print("=== First 200 rows of simulation results ===")
print(df.head(200))

print("=== Overall Stats ===")
for k, v in overall.items():
    print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")

print("\n=== Cause-of-Death Summary ===")
print(summary)

# ----------------------------
# Plots
# ----------------------------

# Histogram of time to death
plt.figure()
plt.hist(df["time_to_death_min"], bins=50)
plt.xlabel("Time to death (minutes)")
plt.ylabel("Frequency")
plt.title("Distribution of Time to Death (minutes) across simulations")
plt.show()

# Bar chart of cause frequencies
cause_counts = df["cause"].value_counts().sort_values(ascending=False)
plt.figure()
plt.bar(cause_counts.index, cause_counts.values)
plt.xticks(rotation=45, ha='right')
plt.ylabel("Count")
plt.title("Cause of Death Frequency")
plt.tight_layout()
plt.show()

csv_path
