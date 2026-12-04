
from pathlib import Path

import cvxpy as cp
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

DAILY_FILE = PROCESSED_DIR / "daily_consumption_cost_complete.csv"
TARIFF_FILE = PROCESSED_DIR / "hourly_electricity_tariff_illustrative.csv"


def solve_convex_model():

    daily_df = pd.read_csv(DAILY_FILE)
    tariff_df = pd.read_csv(TARIFF_FILE)

   
    selected_day = daily_df.iloc[0]

    daily_energy = selected_day["daily_energy_kwh"]
    selected_date = selected_day["date"]
    x_max = selected_day["maximum_hourly_energy_kwh"]

    if daily_energy < 0 or x_max < 0:
        raise ValueError(
            "Daily energy and maximum hourly load must be non-negative."
        )

    if daily_energy > 24 * x_max:
        raise ValueError(
            "The optimization problem is infeasible: "
            "daily energy exceeds the maximum possible energy."
        )

   
    tariff_df = tariff_df.sort_values("hour")
    prices = tariff_df["price_eur_per_kwh"].to_numpy()

    if len(prices) != 24:
        raise ValueError("Expected exactly 24 hourly electricity prices.")

    
    x = cp.Variable(24, name="hourly_consumption")

    
    objective = cp.Minimize(cp.sum(cp.multiply(prices, x)))

    constraints = [
        cp.sum(x) == daily_energy,
        x >= 0,
        x <= x_max
    ]

    
    problem = cp.Problem(objective, constraints)

    
    print("Is objective convex?", objective.expr.is_convex())

    if not problem.is_dcp():
        raise ValueError("The optimization problem is not DCP compliant.")

    print("Is problem DCP compliant?", problem.is_dcp())

    problem.solve()

    if problem.status != cp.OPTIMAL:
        raise RuntimeError(
            f"Optimization failed. Status: {problem.status}"
        )

    results_df = pd.DataFrame({
        "hour": range(24),
        "price_eur_per_kwh": prices,
        "optimal_consumption_kwh": x.value,
        "hourly_cost_eur": prices * x.value
    })

    # Save optimization results
    output_dir = PROJECT_ROOT / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        output_dir / "original_convex_results.csv",
        index=False
    )

    print("\nResults saved successfully!")

    
    print("\n" + "=" * 45)
    print("ORIGINAL CONVEX ENERGY OPTIMIZATION")
    print("=" * 45)

    print("Selected date:", selected_date)
    print(f"Daily energy demand: {daily_energy:.4f} kWh")
    print(f"Maximum hourly load: {x_max:.4f} kWh")

    print("\nOptimization status:", problem.status)
    print(f"Minimum electricity cost: {problem.value:.4f} EUR")

    print("\nOptimal hourly consumption:")

    for hour in range(24):
        print(
            f"Hour {hour:02d}: "
            f"{x.value[hour]:.4f} kWh | "
            f"Price: {prices[hour]:.4f} EUR/kWh | "
            f"Cost: {results_df.iloc[hour]['hourly_cost_eur']:.4f} EUR"
        )

    print("\nTotal optimized energy:",
          f"{sum(x.value):.4f} kWh")

    print("Original recorded cost:",
          f"{selected_day['daily_cost_eur']:.4f} EUR")

    print("Optimization successful:", problem.status == cp.OPTIMAL)

    return {
        "problem": problem,
        "optimal_consumption": x.value,
        "optimal_cost": problem.value,
        "prices": prices,
        "daily_energy": daily_energy,
        "x_max": x_max,
        "selected_date": selected_date,
        "results_df": results_df
    }


if __name__ == "__main__":
    results = solve_convex_model()
