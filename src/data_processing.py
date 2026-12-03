
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "household_power_consumption.txt"

# Load the original dataset
df = pd.read_csv(
    RAW_DATA_PATH,
    sep=";",
    na_values=["?"],
    low_memory=False
)

# Display basic information
print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)

print(f"Number of rows: {len(df):,}")
print(f"Number of columns: {len(df.columns)}")

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values per column:")
print(df.isna().sum())

print("\nFirst five records:")
print(df.head())

# Combine date and time for date-range inspection
df["datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%d/%m/%Y %H:%M:%S",
    errors="coerce"
)

print("\nDate range:")
print("Start:", df["datetime"].min())
print("End:  ", df["datetime"].max())

print("\nDuplicate rows:", df.duplicated().sum())
print("\nInvalid datetime values:", df["datetime"].isna().sum())

# Investigate missing-value patterns

measurement_cols = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3"
]

# Count missing values in each row
missing_pattern = df[measurement_cols].isna().sum(axis=1)

print("\n" + "=" * 60)
print("MISSING DATA INVESTIGATION")
print("=" * 60)

print("\nNumber of missing measurement columns per row:")
print(missing_pattern.value_counts().sort_index())

# Check whether all measurements are missing together
all_missing = missing_pattern == len(measurement_cols)

print("\nRows where all measurements are missing:", all_missing.sum())
print("Rows where only some measurements are missing:",
      ((missing_pattern > 0) & (missing_pattern < len(measurement_cols))).sum())

# Missing values by year
missing_by_year = (
    df.loc[all_missing]
    .groupby(df.loc[all_missing, "datetime"].dt.year)
    .size()
)

print("\nCompletely missing records by year:")
print(missing_by_year)

# Check timestamp intervals
time_diff = df["datetime"].diff()

print("\nTimestamp intervals:")
print(time_diff.value_counts().head(10))

# Initial data cleaning

def clean_dataset(data):
    """
    Clean the household electricity dataset.

    - Create a datetime column.
    - Remove records with all measurement values missing.
    - Preserve valid measurements without interpolation.
    """

    cleaned = data.copy()

    # Convert measurement columns to numeric
    for col in measurement_cols:
        cleaned[col] = pd.to_numeric(
            cleaned[col],
            errors="coerce"
        )

    # Remove records where all measurements are missing
    cleaned = cleaned.dropna(subset=["Global_active_power"])

    # Sort records chronologically
    cleaned = cleaned.sort_values("datetime")

    # Reset row index
    cleaned = cleaned.reset_index(drop=True)

    return cleaned


# Apply cleaning
cleaned_df = clean_dataset(df)

print("\n" + "=" * 60)
print("CLEANING RESULTS")
print("=" * 60)

print("Original records:", len(df))
print("Records after cleaning:", len(cleaned_df))
print("Removed records:", len(df) - len(cleaned_df))

print("\nRemaining missing values:")
print(cleaned_df[measurement_cols].isna().sum())

print("\nCleaned dataset shape:", cleaned_df.shape)


def aggregate_hourly(cleaned):
    """
    Aggregate minute-level electricity readings into hourly data.

    Only retain hours with at least 54 valid active-power readings.
    """

    data = cleaned.copy()
    data = data.set_index("datetime")

    # Aggregate hourly measurements
    hourly = data.resample("h").agg({
        "Global_active_power": ["mean", "count"],
        "Global_reactive_power": "mean",
        "Voltage": "mean",
        "Global_intensity": "mean",
        "Sub_metering_1": "sum",
        "Sub_metering_2": "sum",
        "Sub_metering_3": "sum"
    })

    # Flatten column names
    hourly.columns = [
        "_".join(col).strip("_")
        for col in hourly.columns
    ]

    # Rename important columns
    hourly = hourly.rename(columns={
        "Global_active_power_mean": "average_power_kw",
        "Global_active_power_count": "valid_readings",
        "Global_reactive_power_mean": "average_reactive_power_kw",
        "Voltage_mean": "average_voltage_v",
        "Global_intensity_mean": "average_intensity_a",
        "Sub_metering_1_sum": "sub_metering_1_wh",
        "Sub_metering_2_sum": "sub_metering_2_wh",
        "Sub_metering_3_sum": "sub_metering_3_wh"
    })

    # Calculate hourly energy
    hourly["hourly_energy_kwh"] = hourly["average_power_kw"]

    # Calculate data coverage
    hourly["coverage_percentage"] = (
        hourly["valid_readings"] / 60 * 100
    )

    # Retain hours with at least 90% coverage
    hourly = hourly[hourly["valid_readings"] >= 54].copy()

    # Add time-related features
    hourly["hour"] = hourly.index.hour
    hourly["day_of_week"] = hourly.index.dayofweek
    hourly["month"] = hourly.index.month
    hourly["date"] = hourly.index.date

    return hourly.reset_index(names="datetime")


# Apply hourly aggregation
hourly_df = aggregate_hourly(cleaned_df)

print("\n" + "=" * 60)
print("HOURLY AGGREGATION RESULTS")
print("=" * 60)

print("Number of hourly records:", len(hourly_df))
print("First five hourly records:")
print(hourly_df.head())

print("\nHourly energy statistics:")
print(hourly_df["hourly_energy_kwh"].describe())

print("\nCoverage statistics:")
print(hourly_df["coverage_percentage"].describe())

print("\nHours with fewer than 60 readings:",
      (hourly_df["valid_readings"] < 60).sum())

# Daily aggregation and completeness inspection

daily_df = (
    hourly_df.groupby("date")
    .agg(
        daily_energy_kwh=("hourly_energy_kwh", "sum"),
        valid_hours=("hourly_energy_kwh", "count"),
        average_hourly_energy_kwh=("hourly_energy_kwh", "mean"),
        maximum_hourly_energy_kwh=("hourly_energy_kwh", "max")
    )
    .reset_index()
)

# Inspect the number of available hours per day
print("\n" + "=" * 60)
print("DAILY AGGREGATION RESULTS")
print("=" * 60)

print("Number of calendar days:", len(daily_df))

print("\nDistribution of valid hourly records per day:")
print(daily_df["valid_hours"].value_counts().sort_index())

print("\nDaily energy statistics (available hours only):")
print(daily_df["daily_energy_kwh"].describe())

print("\nDays with exactly 24 valid hours:",
      (daily_df["valid_hours"] == 24).sum())

print("\nDays with fewer than 24 valid hours:",
      (daily_df["valid_hours"] < 24).sum())

print("\nDays with more than 24 valid hours:",
      (daily_df["valid_hours"] > 24).sum())

# Separate complete and incomplete days

complete_daily_df = daily_df[
    daily_df["valid_hours"] == 24
].copy()

print("\nComplete-day energy statistics:")
print(complete_daily_df["daily_energy_kwh"].describe())

# Create processed data directory
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Save hourly dataset
hourly_path = PROCESSED_DIR / "hourly_consumption.csv"
hourly_df.to_csv(hourly_path, index=False)

# Save all daily records with coverage information
daily_path = PROCESSED_DIR / "daily_consumption_all_days.csv"
daily_df.to_csv(daily_path, index=False)

# Save only complete days
complete_daily_path = (
    PROCESSED_DIR / "daily_consumption_complete.csv"
)
complete_daily_df.to_csv(complete_daily_path, index=False)

print("\n" + "=" * 60)
print("PROCESSED DATASETS SAVED")
print("=" * 60)

print("Hourly dataset:", hourly_path)
print("All daily records:", daily_path)
print("Complete daily records:", complete_daily_path)

print("\nHourly records:", len(hourly_df))
print("All daily records:", len(daily_df))
print("Complete daily records:", len(complete_daily_df))
