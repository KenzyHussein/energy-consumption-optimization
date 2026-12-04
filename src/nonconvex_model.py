from pathlib import Path

import cvxpy as cp
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

DAILY_FILE = PROCESSED_DIR / "daily_consumption_cost_complete.csv"
TARIFF_FILE = PROCESSED_DIR / "hourly_electricity_tariff_illustrative.csv"


def build_nonconvex_model():

    daily_df = pd.read_csv(DAILY_FILE)
    tariff_df = pd.read_csv(TARIFF_FILE)

    selected_day = daily_df.iloc[0]

    daily_energy = selected_day["daily_energy_kwh"]
    selected_date = selected_day["date"]
    x_max = selected_day["maximum_hourly_energy_kwh"]

    tariff_df = tariff_df.sort_values("hour")
    prices = tariff_df["price_eur_per_kwh"].to_numpy()


    if daily_energy < 0 or x_max < 0:
        raise ValueError(
            "Daily energy and maximum hourly load must be non-negative."
        )

    if daily_energy > 24 * x_max:
        raise ValueError(
            "The optimization problem is infeasible."
        )

    if len(prices) != 24:
        raise ValueError(
            "Expected exactly 24 hourly electricity prices."
        )

    if (prices <= 0).any():
        raise ValueError(
            "Electricity prices must be positive."
        )


    x = cp.Variable(24, name="hourly_consumption")

    objective = cp.Minimize(
        cp.sum(cp.multiply(prices, cp.sqrt(x)))
    )

    constraints = [
        cp.sum(x) == daily_energy,
        x >= 0,
        x <= x_max
    ]

    problem = cp.Problem(objective, constraints)


    print("Number of decision variables:", x.size)

    print("Is objective convex?", objective.expr.is_convex())

    print("Is objective concave?", objective.expr.is_concave())

    print("Are all constraints DCP compliant?", all(c.is_dcp() for c in constraints))

    print("Is problem DCP compliant?", problem.is_dcp())

    try:
        problem.solve()

    except cp.error.DCPError:
        print("The non-convex problem cannot be solved "
              "using standard DCP rules.")


    return {
        "problem": problem,
        "objective": objective,
        "constraints": constraints,
        "decision_variables": x,
        "prices": prices,
        "daily_energy": daily_energy,
        "x_max": x_max,
        "selected_date": selected_date
    }    


def visualize_nonconvex_objective(prices, x_max):

    energy = np.linspace(0, x_max, 200)

    peak_price = max(prices)
    off_peak_price = min(prices)

    peak_objective = peak_price * np.sqrt(energy)
    off_peak_objective = off_peak_price * np.sqrt(energy)

    plt.figure(figsize=(8, 5))

    plt.plot(
        energy,
        peak_objective,
        label="Peak hours",
        color="red",
        linewidth=2
    )

    plt.plot(
        energy,
        off_peak_objective,
        label="Off-peak hours",
        color="blue",
        linewidth=2
    )

    plt.title("Non-Convex Objective - Hourly Components")
    plt.xlabel("Hourly Energy Consumption (kWh)")
    plt.ylabel("Modified Objective Value")

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_dir = PROJECT_ROOT / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "nonconvex_objective.png"

    plt.savefig(output_file, dpi=300)

    print("Non-convex objective plot saved successfully!")

    plt.show()
    plt.close()

   
if __name__ == "__main__":
    results = build_nonconvex_model()
    visualize_nonconvex_objective(results["prices"], results["x_max"])
   
