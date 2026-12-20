"""Reproducible EDA and feature engineering for the Google Play Store dataset."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "googleplaystore.csv"
OUTPUT_DATA = BASE_DIR / "googleplaystore_processed.csv"
OUTPUT_PLOT_DIR = BASE_DIR / "plots"
OUTPUT_PLOT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")


def parse_size_mb(value):
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if text.upper() in {"VARIES WITH DEVICE", "-"}:
        return np.nan
    if text.endswith("M"):
        return pd.to_numeric(text[:-1], errors="coerce")
    if text.endswith("k"):
        return pd.to_numeric(text[:-1], errors="coerce") / 1000
    return np.nan


def parse_numeric_compact(value):
    if pd.isna(value):
        return np.nan
    text = str(value).strip().replace(",", "").replace("+", "")
    return pd.to_numeric(text, errors="coerce")


def winsorize(series, lower_quantile=0.01, upper_quantile=0.99):
    lower = series.quantile(lower_quantile)
    upper = series.quantile(upper_quantile)
    return series.clip(lower=lower, upper=upper)


def save_bar(data, x, y, title, filename, horizontal=False):
    fig, ax = plt.subplots(figsize=(11, 6))
    if horizontal:
        sns.barplot(data=data, y=y, x=x, hue=y, legend=False, ax=ax)
        ax.set_ylabel("")
    else:
        sns.barplot(data=data, x=x, y=y, hue=x, legend=False, ax=ax)
        ax.tick_params(axis="x", rotation=45)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(OUTPUT_PLOT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    df = pd.read_csv(DATA_PATH)
    original_shape = df.shape

    print("=" * 72)
    print("TASK 1: DATASET UNDERSTANDING")
    print("=" * 72)
    print(f"Source: {DATA_PATH.name}")
    print(f"Original dimensions: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    print("Columns:", list(df.columns))
    print("\nData types:\n", df.dtypes.to_string())
    print("\nSample records:\n", df.head().to_string(index=False))

    print("\n" + "=" * 72)
    print("TASK 2: DATA QUALITY ASSESSMENT")
    print("=" * 72)
    print("Missing values:\n", df.isna().sum().to_string())
    print("Exact duplicate rows:", df.duplicated().sum())
    print("Duplicate app names:", df.duplicated(subset="App", keep=False).sum())

    cleaned = df.copy()

    # The malformed row shifts all fields left in the source and has an invalid rating/category combination.
    cleaned = cleaned.loc[cleaned["Category"] != "1.9"]
    cleaned["Rating"] = pd.to_numeric(cleaned["Rating"], errors="coerce")
    cleaned = cleaned.loc[cleaned["Rating"].between(1, 5) | cleaned["Rating"].isna()]

    # Convert numeric-looking text to numeric types.
    cleaned["Reviews"] = pd.to_numeric(cleaned["Reviews"].str.replace(",", "", regex=False), errors="coerce")
    cleaned["Installs"] = cleaned["Installs"].map(parse_numeric_compact)
    cleaned["Price"] = pd.to_numeric(cleaned["Price"].str.replace("$", "", regex=False), errors="coerce")
    cleaned["Size_MB"] = cleaned["Size"].map(parse_size_mb)

    # Clean inconsistent text categories and dates.
    text_columns = ["Category", "Type", "Content Rating", "Genres", "App"]
    for column in text_columns:
        cleaned[column] = cleaned[column].astype("string").str.strip()

    cleaned["Last Updated"] = pd.to_datetime(cleaned["Last Updated"], format="%B %d, %Y", errors="coerce")

    # Resolve duplicate apps by keeping the newest release record.
    cleaned = cleaned.sort_values("Last Updated").drop_duplicates(subset="App", keep="last")

    # Ratings are a central app attribute; impute within category and then globally.
    category_median = cleaned.groupby("Category", observed=True)["Rating"].transform("median")
    cleaned["Rating"] = cleaned["Rating"].fillna(category_median)
    cleaned["Rating"] = cleaned["Rating"].fillna(cleaned["Rating"].median())

    # Fill a few sparse categorical fields using explicit unknown labels.
    cleaned["Type"] = cleaned["Type"].fillna("Unknown")
    cleaned["Content Rating"] = cleaned["Content Rating"].fillna("Unrated")
    cleaned["Android Ver"] = cleaned["Android Ver"].fillna("Unknown")
    cleaned["Current Ver"] = cleaned["Current Ver"].fillna("Unknown")

    # Remove records with no usable install or review value.
    cleaned = cleaned.dropna(subset=["Installs", "Reviews"])

    print("Malformed/invalid rows removed:", original_shape[0] - cleaned.shape[0] - cleaned.duplicated(subset="App").sum())
    print("Rows after cleaning and app deduplication:", cleaned.shape[0])
    print("Remaining exact duplicates:", cleaned.duplicated().sum())
    print("Remaining missing values:\n", cleaned.isna().sum().to_string())

    print("\nOutlier thresholds:")
    for column in ["Rating", "Reviews", "Installs", "Price", "Size_MB"]:
        if column in cleaned:
            print(f"  {column}: 1%={cleaned[column].quantile(.01):.2f}, 99%={cleaned[column].quantile(.99):.2f}")

    print("\n" + "=" * 72)
    print("TASK 3: EXPLORATORY DATA ANALYSIS")
    print("=" * 72)
    print("Numerical summary:\n", cleaned[["Rating", "Reviews", "Installs", "Price", "Size_MB"]].describe().T.to_string())
    print("Categorical counts:\nCategory\n", cleaned["Category"].value_counts().head(10).to_string())

    # Univariate distributions.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(cleaned["Rating"], bins=30, kde=True, ax=axes[0], color="#2A6F97")
    axes[0].set_title("App Rating Distribution")
    sns.histplot(np.log10(cleaned["Installs"] + 1), bins=30, kde=True, ax=axes[1], color="#D97706")
    axes[1].set_title("Install Count Distribution (log10 scale)")
    fig.tight_layout()
    fig.savefig(OUTPUT_PLOT_DIR / "01_univariate_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    top_categories = cleaned["Category"].value_counts().head(12).rename_axis("Category").reset_index(name="Count")
    save_bar(top_categories, "Count", "Category", "Top 12 App Categories", "02_category_counts.png", horizontal=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=cleaned, x="Type", y="Rating", hue="Type", legend=False, ax=ax)
    ax.set_title("Rating by App Type")
    fig.tight_layout()
    fig.savefig(OUTPUT_PLOT_DIR / "03_rating_by_type.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Bivariate and multivariate relationships.
    scatter = cleaned[["Rating", "Reviews", "Installs", "Price", "Size_MB"]].dropna()
    scatter["log_reviews"] = np.log10(scatter["Reviews"] + 1)
    scatter["log_installs"] = np.log10(scatter["Installs"] + 1)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(data=scatter.sample(min(5000, len(scatter)), random_state=42), x="log_reviews", y="Rating", alpha=.25, ax=ax)
    ax.set_xlabel("Log10 Reviews")
    ax.set_title("Rating vs Review Volume")
    fig.tight_layout()
    fig.savefig(OUTPUT_PLOT_DIR / "04_rating_vs_reviews.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(data=scatter.sample(min(5000, len(scatter)), random_state=42), x="log_installs", y="Rating", hue="Price", palette="viridis", alpha=.35, ax=ax)
    ax.set_xlabel("Log10 Installs")
    ax.set_title("Rating vs Installs, Colored by Price")
    fig.tight_layout()
    fig.savefig(OUTPUT_PLOT_DIR / "05_rating_vs_installs.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    corr = cleaned[["Rating", "Reviews", "Installs", "Price", "Size_MB"]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Numeric Feature Correlation")
    fig.tight_layout()
    fig.savefig(OUTPUT_PLOT_DIR / "06_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\nTop category average ratings:\n", cleaned.groupby("Category")["Rating"].mean().sort_values(ascending=False).head(10).to_string())
    print("\nPaid app count:", (cleaned["Type"] == "Paid").sum())
    print("Free app count:", (cleaned["Type"] == "Free").sum())

    print("\n" + "=" * 72)
    print("TASK 4: FEATURE ENGINEERING")
    print("=" * 72)

    engineered = cleaned.copy()

    # 1-5: core normalized numerical features.
    engineered["Size_MB"] = engineered["Size_MB"]
    engineered["Log_Installs"] = np.log10(engineered["Installs"] + 1)
    engineered["Log_Reviews"] = np.log10(engineered["Reviews"] + 1)
    engineered["Reviews_Per_Install"] = (engineered["Reviews"] / engineered["Installs"].replace(0, np.nan)).clip(upper=1).fillna(0)
    engineered["Is_Paid"] = (engineered["Type"] == "Paid").astype("int8")

    # 6-10: pricing, text, time, and category features.
    engineered["Price_Tier"] = pd.cut(engineered["Price"], bins=[-0.01, 0, 1, 5, 1000], labels=["Free", "Low", "Medium", "High"])
    engineered["App_Name_Length"] = engineered["App"].str.len().astype("Int64")
    engineered["Primary_Genre"] = engineered["Genres"].str.split(";", regex=False).str[0]
    engineered["Genre_Count"] = engineered["Genres"].str.count(";").fillna(0).astype("int8") + 1
    engineered["Update_Year"] = engineered["Last Updated"].dt.year

    # 11-15: binned rating, audience, age, and group-level aggregates.
    engineered["Rating_Band"] = pd.cut(engineered["Rating"], bins=[0, 3.5, 4.2, 5], labels=["Low", "Good", "Excellent"])
    engineered["Audience_Group"] = engineered["Content Rating"].replace({"Everyone 10+": "Teen_and_Above", "Mature 17+": "Teen_and_Above", "Adults only 18+": "Teen_and_Above", "Teen": "Teen_and_Above"})
    reference_date = engineered["Last Updated"].max()
    engineered["Days_Since_Update"] = (reference_date - engineered["Last Updated"]).dt.days
    engineered["Category_Avg_Rating"] = engineered.groupby("Category", observed=True)["Rating"].transform("mean")
    engineered["Category_Median_Installs"] = engineered.groupby("Category", observed=True)["Installs"].transform("median")

    engineered["Reviews_Winsorized"] = winsorize(engineered["Reviews"])
    engineered["Installs_Winsorized"] = winsorize(engineered["Installs"])

    engineered = engineered.drop(columns=["Size"])
    engineered.to_csv(OUTPUT_DATA, index=False)

    feature_columns = ["Size_MB", "Log_Installs", "Log_Reviews", "Reviews_Per_Install", "Is_Paid", "Price_Tier", "App_Name_Length", "Primary_Genre", "Genre_Count", "Update_Year", "Rating_Band", "Audience_Group", "Days_Since_Update", "Category_Avg_Rating", "Category_Median_Installs", "Reviews_Winsorized", "Installs_Winsorized"]
    print("Engineered feature count:", len(feature_columns))
    print("Feature names:", feature_columns)
    print("\nEngineered data types:\n", engineered[feature_columns].dtypes.to_string())
    print("\nEngineered missing values:\n", engineered[feature_columns].isna().sum().to_string())
    print("\nFeature preview:\n", engineered[["App", *feature_columns[:10]]].head().to_string(index=False))

    print("\n" + "=" * 72)
    print("TASK 5: FINAL SUMMARY")
    print("=" * 72)
    print(f"Original dataset: {original_shape[0]} rows x {original_shape[1]} columns")
    print(f"Final processed dataset: {engineered.shape[0]} rows x {engineered.shape[1]} columns")
    print(f"Processed CSV: {OUTPUT_DATA}")

    top_category = cleaned["Category"].value_counts().index[0]
    paid_median = cleaned.loc[cleaned["Type"] == "Paid", "Rating"].median()
    free_median = cleaned.loc[cleaned["Type"] == "Free", "Rating"].median()

    observations = [
        f"The source contains {original_shape[0]:,} records and {original_shape[1]} attributes.",
        f"Cleaning and app deduplication produced {engineered.shape[0]:,} records for the processed dataset.",
        f"The most common category is {top_category}, indicating the app market is concentrated in a few dominant categories.",
        f"Free apps have a median rating of {free_median:.2f}; paid apps have a median rating of {paid_median:.2f}.",
        f"Installs and reviews are highly right-skewed, so log-scale views and winsorized copies are more interpretable.",
        f"The 99th-percentile review threshold is {cleaned['Reviews'].quantile(.99):,.0f}, while median installs are {cleaned['Installs'].median():,.0f}.",
        f"The highest average category rating is {cleaned.groupby('Category')['Rating'].mean().max():.2f}, showing meaningful category differences.",
        f"There is {corr.loc['Rating', 'Reviews']:.2f} correlation between rating and raw review count in this cleaned snapshot.",
        f"Paid apps account for only {(cleaned['Type'] == 'Paid').mean():.1%} of the deduplicated records.",
        f"The update age feature ranges from {engineered['Days_Since_Update'].min()} to {engineered['Days_Since_Update'].max()} days relative to the newest record.",
        f"Primary genre and genre count preserve specialization better than only using the broad category label.",
        f"Log reviews, log installs, and winsorized values reduce the influence of extreme products without deleting observations.",
    ]

    print("\nKey observations:")
    for index, observation in enumerate(observations, 1):
        print(f"{index}. {observation}")


if __name__ == "__main__":
    main()
