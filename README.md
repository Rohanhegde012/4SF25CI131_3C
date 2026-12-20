# Google Play Store EDA and Feature Engineering

## Overview

This project explores the Google Play Store app dataset using Python and Pandas. It covers dataset understanding, data quality assessment, cleaning, univariate/bivariate/multivariate EDA, feature engineering, visualization, and final reporting.

Repository folder: `4SF25CI131_ASSESSMENT`.

## Dataset

- **Source:** [Google Play Store dataset](https://raw.githubusercontent.com/krishnaik06/playstore-Dataset/main/googleplaystore.csv)
- **Original file:** `googleplaystore.csv`
- **Domain:** Mobile application marketplace
- **Purpose:** Understand app characteristics associated with ratings, installation reach, pricing, category, size, and update activity.
- **Original dimensions:** 10,841 rows x 13 columns

Important attributes include app name, category, rating, reviews, size, installs, app type, price, content rating, genres, and last update date.

## Methodology

1. Inspected dimensions, data types, memory usage, sample records, missing values, duplicates, and malformed records.
2. Removed the malformed record, parsed text-based numeric fields, normalized app size units, converted dates, and deduplicated app names by keeping the latest update.
3. Imputed missing ratings by category median and fallback global median. Sparse categorical fields received explicit labels.
4. Compared distributions, category counts, ratings by app type, review/install relationships, price patterns, and numeric correlations.
5. Engineered normalized, binning, date, text, aggregation, and domain-specific features.
6. Saved the cleaned and transformed records to `googleplaystore_processed.csv`.

## Key Findings

- Cleaning and app deduplication produced 9,659 processed records.
- The Family category has the largest number of apps in the cleaned dataset.
- Free and paid apps have similar median ratings in this sample.
- Reviews and installs are strongly right-skewed, making logarithmic views and winsorized values useful.
- The highest average category rating is approximately 4.45.
- Rating has only a weak relationship with raw review volume.
- Paid apps represent about 7.8% of the deduplicated records.
- Primary genre and genre count provide more useful specialization detail than a broad category alone.

## Engineered Features

The processed dataset contains 17 new features:

1. `Size_MB`: app size normalized to megabytes; "Varies with device" values remain missing.
2. `Log_Installs`: log10-transformed install count for skew reduction.
3. `Log_Reviews`: log10-transformed review count for skew reduction.
4. `Reviews_Per_Install`: engagement ratio capped at 1 and set to 0 for zero-install records.
5. `Is_Paid`: binary indicator derived from app type.
6. `Price_Tier`: free, low, medium, or high price band.
7. `App_Name_Length`: character count of app name.
8. `Primary_Genre`: first genre before the semicolon separator.
9. `Genre_Count`: number of listed genres.
10. `Update_Year`: year extracted from the update date.
11. `Rating_Band`: low, good, or excellent rating category.
12. `Audience_Group`: simplified age/audience grouping.
13. `Days_Since_Update`: days between app update and the newest update in the dataset.
14. `Category_Avg_Rating`: category-level mean rating.
15. `Category_Median_Installs`: category-level median install count.
16. `Reviews_Winsorized`: review count clipped at the 1st and 99th percentiles.
17. `Installs_Winsorized`: install count clipped at the 1st and 99th percentiles.

The aggregation features are descriptive only and do not introduce a future/outcome target. The project does not build a predictive model, so there is no target leakage concern from the available app metadata.

## Visualizations

The `plots/` directory contains:

- `01_univariate_distributions.png`
- `02_category_counts.png`
- `03_rating_by_type.png`
- `04_rating_vs_reviews.png`
- `05_rating_vs_installs.png`
- `06_correlation_heatmap.png`

## How to Run

Create or activate a Python environment and install dependencies:

```powershell
python -m pip install pandas numpy matplotlib seaborn jupyter
python analysis.py
```

The script reads `googleplaystore.csv`, prints the complete analysis, writes `googleplaystore_processed.csv`, and saves plots in `plots/`.

## Outputs

- `googleplaystore.csv`: original source dataset
- `googleplaystore_processed.csv`: cleaned and feature-engineered dataset
- `analysis.py`: reproducible analysis and feature pipeline
- `plots/`: generated EDA charts

## Assumptions and Limitations

- Duplicate app names are resolved using the latest update date available.
- "Varies with device" app sizes cannot be converted numerically and remain missing.
- Category median rating is a reasonable imputation method but may not reflect missingness mechanisms.
- Winsorization reduces extreme-value influence without removing records.
- The dataset is a historical snapshot and may not represent current Play Store conditions.
