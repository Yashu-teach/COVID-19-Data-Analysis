#!/usr/bin/env python3

import os
import re
import argparse
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def find_jhu_confirmed(start_dir="."):
    # Common candidate paths
    candidates = [
        os.path.join(start_dir, "csse_covid_19_time_series", "time_series_covid19_confirmed_global.csv"),
        os.path.join(start_dir, "time_series_covid19_confirmed_global.csv"),
        os.path.join(start_dir, "csse_covid_19_data", "csse_covid_19_time_series", "time_series_covid19_confirmed_global.csv"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    # fallback: search recursively for filenames containing 'time' and 'confirm'
    for root, dirs, files in os.walk(start_dir):
        for f in files:
            name = f.lower()
            if name.endswith(".csv") and "time" in name and "confirm" in name:
                return os.path.join(root, f)
    # last fallback: csv with 'confirmed' in filename
    for root, dirs, files in os.walk(start_dir):
        for f in files:
            if f.lower().endswith(".csv") and "confirmed" in f.lower():
                return os.path.join(root, f)
    return None

def detect_date_columns(cols):
    # Typical JHU date formats: M/D/YY (e.g. 1/22/20) or YYYY-MM-DD
    dcols = []
    p1 = re.compile(r'^\d{1,2}/\d{1,2}/\d{2,4}$')   # M/D/YY or M/D/YYYY
    p2 = re.compile(r'^\d{4}-\d{2}-\d{2}$')        # YYYY-MM-DD
    for c in cols:
        if p1.match(c) or p2.match(c):
            dcols.append(c)
    return dcols

def load_and_tidy(file_path):
    print(f"Loading: {file_path}")
    df = pd.read_csv(file_path, low_memory=False)
    # find country and province column names (JHU variants)
    country_col = next((c for c in df.columns if c.lower().startswith("country")), None)
    province_col = next((c for c in df.columns if c.lower().startswith("province")), None)
    lat_col = next((c for c in df.columns if c.lower() in ("lat","latitude")), None)
    long_col = next((c for c in df.columns if c.lower() in ("long","longitude")), None)

    date_cols = detect_date_columns(df.columns)
    if not date_cols:
        raise ValueError("No date columns detected. Check the CSV file (expected columns like '1/22/20' or '2020-01-22').")

    id_vars = [c for c in [province_col, country_col, lat_col, long_col] if c is not None]
    # Melt to long format
    df_long = df.melt(id_vars=id_vars, value_vars=date_cols, var_name="date", value_name="cases")
    # standardize column name
    if country_col and country_col != "Country_Region":
        df_long = df_long.rename(columns={country_col: "Country_Region"})
    else:
        df_long = df_long.rename(columns={country_col: "Country_Region"}) if country_col else df_long

    # parse dates
    df_long["date"] = pd.to_datetime(df_long["date"], infer_datetime_format=True, errors="coerce")
    df_long = df_long.dropna(subset=["date"])  # drop rows whose date failed parse
    df_long["cases"] = pd.to_numeric(df_long["cases"], errors="coerce").fillna(0).astype(int)

    # Group by country and date (sum provinces)
    grouped = df_long.groupby(["Country_Region", "date"], as_index=False)["cases"].sum()
    grouped = grouped.sort_values(["Country_Region", "date"])
    # compute daily new cases (non-negative)
    grouped["daily_new"] = grouped.groupby("Country_Region")["cases"].diff().fillna(grouped["cases"])
    grouped["daily_new"] = grouped["daily_new"].clip(lower=0).astype(int)
    return grouped

def plot_top_countries(df_grouped, top_n=6, plots_folder="plots"):
    latest_date = df_grouped["date"].max()
    latest = df_grouped[df_grouped["date"] == latest_date]
    top_countries = latest.sort_values("cases", ascending=False).head(top_n)["Country_Region"].tolist()
    os.makedirs(plots_folder, exist_ok=True)

    # Cumulative plot
    plt.figure(figsize=(12,6))
    for c in top_countries:
        s = df_grouped[df_grouped["Country_Region"] == c]
        plt.plot(s["date"], s["cases"], label=c)
    plt.title(f"Top {top_n} countries by cumulative confirmed cases (as of {latest_date.date()})")
    plt.xlabel("Date")
    plt.ylabel("Cumulative confirmed cases")
    plt.legend()
    plt.grid(alpha=0.2)
    out1 = os.path.join(plots_folder, f"top_{top_n}_cumulative_{latest_date.date()}.png")
    plt.tight_layout()
    plt.savefig(out1)
    print(f"Saved cumulative plot: {out1}")
    plt.show()
    plt.close()

    # Daily new cases (moving-average smoothed)
    plt.figure(figsize=(12,6))
    for c in top_countries:
        s = df_grouped[df_grouped["Country_Region"] == c].copy()
        s["ma7"] = s["daily_new"].rolling(7, min_periods=1).mean()
        plt.plot(s["date"], s["ma7"], label=f"{c} (7d MA)")
    plt.title(f"Top {top_n} countries — Daily new cases (7-day MA)")
    plt.xlabel("Date")
    plt.ylabel("Daily new cases (7-day MA)")
    plt.legend()
    plt.grid(alpha=0.2)
    out2 = os.path.join(plots_folder, f"top_{top_n}_daily_new_ma7_{latest_date.date()}.png")
    plt.tight_layout()
    plt.savefig(out2)
    print(f"Saved daily-new plot: {out2}")
    plt.show()
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Simple JHU COVID-19 time series analysis")
    parser.add_argument("--input", "-i", help="Path to time_series_covid19_confirmed_global.csv (optional)", default=None)
    parser.add_argument("--top", type=int, help="Number of top countries to plot", default=6)
    parser.add_argument("--output-csv", help="Save aggregated results to CSV (optional)", default=None)
    parser.add_argument("--plots-folder", help="Folder to save plots", default="plots")
    args = parser.parse_args()

    input_path = args.input or find_jhu_confirmed(".")
    if not input_path or not os.path.exists(input_path):
        print("ERROR: Could not find the JHU confirmed global CSV automatically.")
        print("Put the file in the current folder or pass --input path/to/file.csv")
        # helpful listing
        print("\nFiles in current folder:")
        for f in os.listdir("."):
            print("  ", f)
        return

    grouped = load_and_tidy(input_path)
    print("Loaded and tidied data. Sample:")
    print(grouped.groupby("Country_Region").head(1).reset_index(drop=True).head())

    # Example: print top 10 countries today
    today = grouped["date"].max()
    top_today = grouped[grouped["date"] == today].sort_values("cases", ascending=False).head(10)
    print(f"\nTop 10 countries by cumulative confirmed cases on {today.date()}:")
    print(top_today[["Country_Region", "cases"]].to_string(index=False))

    # plots
    plot_top_countries(grouped, top_n=args.top, plots_folder=args.plots_folder)

    # optional CSV export
    if args.output_csv:
        grouped.to_csv(args.output_csv, index=False)
        print(f"Saved aggregated data to {args.output_csv}")

if __name__ == "__main__":
    main()
