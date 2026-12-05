from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

DAILY_FILE = PROCESSED_DIR / "daily_consumption_cost_complete.csv"
TARIFF_FILE = PROCESSED_DIR / "hourly_electricity_tariff_illustrative.csv"
ORIGINAL_RESULTS_FILE = RESULTS_DIR / "original_convex_results.csv"


def solve_restored_model():

    # 1) Load the same input data used by Member 3 and Member 4
    daily_df = pd.read_csv(DAILY_FILE)
    tariff_df = pd.read_csv(TARIFF_FILE)

    selected_day = daily_df.iloc[0]

    daily_energy = selected_day["daily_energy_kwh"]
    selected_date = selected_day["date"]
    x_max = selected_day["maximum_hourly_energy_kwh"]

    tariff_df = tariff_df.sort_values("hour")
    prices = tariff_df["price_eur_per_kwh"].to_numpy()

    # 2) Input checks (same as Member 3 and Member 4)
    # x_max must be strictly positive because we divide by sqrt(x_max).
    if daily_energy < 0 or x_max <= 0:
        raise ValueError(
            "Daily energy must be non-negative and maximum hourly load positive."
        )

    if daily_energy > 24 * x_max:
        raise ValueError(
            "The optimization problem is infeasible: "
            "daily energy exceeds the maximum possible energy."
        )

    if len(prices) != 24:
        raise ValueError("Expected exactly 24 hourly electricity prices.")

    if (prices <= 0).any():
        raise ValueError("Electricity prices must be positive.")

    # 3) Replace the concave term sqrt(x) by its chord on [0, x_max]
    # The chord is the straight line from (0, 0) to (x_max, sqrt(x_max)):
    #     chord(x) = (sqrt(x_max) / x_max) * x = x / sqrt(x_max)
    # It is linear (so convex), it stays below sqrt(x), and it touches
    # sqrt(x) at x = 0 and x = x_max.
    chord_slope = 1 / np.sqrt(x_max)

    # Check numerically that the chord never goes above sqrt(x)
    test_points = np.linspace(0, x_max, 1001)
    chord_below_sqrt = bool(
        np.all(chord_slope * test_points <= np.sqrt(test_points) + 1e-12)
    )

    # 4) Build the restored model: same variables, same constraints
    x = cp.Variable(24, name="hourly_consumption")

    objective = cp.Minimize(
        cp.sum(cp.multiply(prices * chord_slope, x))
    )

    constraints = [
        cp.sum(x) == daily_energy,
        x >= 0,
        x <= x_max
    ]

    problem = cp.Problem(objective, constraints)

    # 5) Convexity and DCP checks
    print("Number of decision variables:", x.size)
    print(f"Chord slope (1 / sqrt(x_max)): {chord_slope:.4f}")
    print("Chord stays below sqrt(x) on [0, x_max]?", chord_below_sqrt)
    print("Is objective convex?", objective.expr.is_convex())
    print("Is objective affine (linear)?", objective.expr.is_affine())
    print("Are all constraints DCP compliant?",
          all(c.is_dcp() for c in constraints))
    print("Is problem DCP compliant?", problem.is_dcp())

    if not problem.is_dcp():
        raise ValueError("The restored problem is not DCP compliant.")

    # 6) Solve
    problem.solve()

    if problem.status != cp.OPTIMAL:
        raise RuntimeError(
            f"Optimization failed. Status: {problem.status}"
        )

    # Solvers can return tiny negative numbers like -1e-10.
    # We clip them to 0 so that np.sqrt does not fail.
    x_opt = np.clip(x.value, 0, x_max)

    # 7) Evaluate the schedule
    cost_eur = np.sum(prices * x_opt)
    lower_bound = problem.value
    member4_score = np.sum(prices * np.sqrt(x_opt))

    # 8) Compare with Member 3
    if not ORIGINAL_RESULTS_FILE.exists():
        raise FileNotFoundError(
            "Run src/convex_model.py first to create "
            "results/original_convex_results.csv"
        )

    original_df = pd.read_csv(ORIGINAL_RESULTS_FILE)
    original_x = original_df["optimal_consumption_kwh"].to_numpy()
    original_cost = original_df["hourly_cost_eur"].sum()
    original_member4_score = np.sum(prices * np.sqrt(np.clip(original_x, 0, None)))
    max_schedule_difference = np.max(np.abs(x_opt - original_x))

    # 9) Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame({
        "hour": range(24),
        "price_eur_per_kwh": prices,
        "optimal_consumption_kwh": x_opt,
        "hourly_cost_eur": prices * x_opt
    })

    results_df.to_csv(
        RESULTS_DIR / "restored_convex_results.csv",
        index=False
    )

    comparison_df = pd.DataFrame({
        "metric": [
            "Daily cost (EUR)",
            "Total energy (kWh)",
            "Largest hourly energy (kWh)",
            "Optimal value of own model",
            "Member 4 score of the schedule",
        ],
        "member3_original": [
            original_cost,
            original_x.sum(),
            original_x.max(),
            original_cost,
            original_member4_score,
        ],
        "member5_restored": [
            cost_eur,
            x_opt.sum(),
            x_opt.max(),
            lower_bound,
            member4_score,
        ],
    })

    comparison_df.to_csv(
        RESULTS_DIR / "restored_vs_original_comparison.csv",
        index=False
    )

    print("\nResults saved successfully!")

    # 10) Print a summary
    print("\n" + "=" * 45)
    print("RESTORED CONVEX ENERGY OPTIMIZATION")
    print("=" * 45)

    print("Selected date:", selected_date)
    print(f"Daily energy demand: {daily_energy:.4f} kWh")
    print(f"Maximum hourly load: {x_max:.4f} kWh")

    print("\nOptimization status:", problem.status)
    print(f"Daily electricity cost: {cost_eur:.4f} EUR")
    print(f"Member 3 daily cost:    {original_cost:.4f} EUR")
    print(f"Largest difference from Member 3 schedule: "
          f"{max_schedule_difference:.6f} kWh")

    print("\nBounds on the best Member 4 score:")
    print(f"Lower bound (restored model optimum): {lower_bound:.4f}")
    print(f"Member 4 score of our schedule:       {member4_score:.4f}")
    print("Lower bound <= Member 4 score?", lower_bound <= member4_score + 1e-9)

    print("\nOptimal hourly consumption:")

    for hour in range(24):
        print(
            f"Hour {hour:02d}: "
            f"{x_opt[hour]:.4f} kWh | "
            f"Price: {prices[hour]:.4f} EUR/kWh | "
            f"Cost: {results_df.iloc[hour]['hourly_cost_eur']:.4f} EUR"
        )

    print("\nTotal optimized energy:", f"{x_opt.sum():.4f} kWh")
    print("Original recorded cost:",
          f"{selected_day['daily_cost_eur']:.4f} EUR")

    return {
        "problem": problem,
        "optimal_consumption": x_opt,
        "optimal_cost_eur": cost_eur,
        "lower_bound": lower_bound,
        "member4_score": member4_score,
        "chord_slope": chord_slope,
        "prices": prices,
        "daily_energy": daily_energy,
        "x_max": x_max,
        "selected_date": selected_date,
        "results_df": results_df,
        "comparison_df": comparison_df
    }


def visualize_chord(x_max):

    energy = np.linspace(0, x_max, 200)

    sqrt_curve = np.sqrt(energy)
    chord_line = energy / np.sqrt(x_max)

    plt.figure(figsize=(8, 5))

    plt.plot(
        energy,
        sqrt_curve,
        label="sqrt(x)  (Member 4, concave)",
        color="blue",
        linewidth=2
    )

    plt.plot(
        energy,
        chord_line,
        label="chord  x / sqrt(x_max)  (Member 5, linear)",
        color="orange",
        linewidth=2,
        linestyle="--"
    )

    plt.title("Restoring Convexity - Chord Below sqrt(x)")
    plt.xlabel("Hourly Energy Consumption (kWh)")
    plt.ylabel("Hourly Term Value (before multiplying by price)")

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.savefig(RESULTS_DIR / "restored_chord.png", dpi=300)

    print("Chord plot saved successfully!")

    plt.show()
    plt.close()


if __name__ == "__main__":
    results = solve_restored_model()
    visualize_chord(results["x_max"])
