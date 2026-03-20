# MSCS 634 - Advanced Data Mining
## Lab 1: Data Visualization, Preprocessing & Statistical Analysis

---

## Purpose

This lab applies core data science techniques - visualization, cleaning, preprocessing, and
statistical analysis - using Pandas, Matplotlib, and Seaborn on a retail sales transaction
dataset. The goal is to develop hands-on fluency with the full data preparation pipeline
before moving into predictive modeling.

---

## Dataset

**Retail Sales Transactions (2022-2023)**

| Property | Value |
|----------|-------|
| Records | 600 rows |
| Attributes | 9 columns |
| Time span | January 2022 - December 2023 |

**Features:** `date`, `category` (5 product types), `region` (4 geographic areas), `units_sold`,
`unit_price`, `sales_amount`, `discount_rate`, `profit`, `customer_rating`

---

## Key Insights from Visualizations

| Visualization | Key Finding |
|---------------|-------------|
| **Scatter Plot** (Sales vs. Profit) | Positive relationship across all categories; Electronics and Furniture cluster at higher sales values; negative-profit transactions tied to heavy discounting |
| **Line Plot** (Monthly Sales Trend) | Clear holiday-season peaks (Nov-Dec) in both years; mid-year dip around June-July; slight upward revenue trend year-over-year |
| **Bar Chart** (Sales by Category & Region) | Electronics has the highest average transaction value; Groceries the lowest; regional pricing is largely uniform (<10% variation) |
| **Histogram** (Sales Amount) | Distribution approximately normal, centered ~$520; majority of transactions in $300-$750 range; one extreme outlier at ~$4,500 |
| **Box Plot** (Profit by Category) | Electronics and Furniture have the widest IQR (most variable profitability); Groceries are consistent but low-margin; one large return event visible near -$800 |
| **Pie Chart** (Revenue Share) | Electronics leads at ~28%; no single category dominates, indicating a diversified portfolio |

---

## Key Insights from Statistical Analysis

| Measure | Finding |
|---------|---------|
| **Mean sales** | ~$519 per transaction |
| **Median profit** | ~$60 (right-skewed due to high-discount outliers) |
| **Highest std dev** | `sales_amount` (180) and `profit` (63) - most variable features |
| **Strongest correlation** | `units_sold` <-> `sales_amount` (+0.89) |
| **Discount erosion** | `discount_rate` <-> `profit` (-0.31) - each 1% increase in discount reduces expected profit |
| **Rating independence** | `customer_rating` has near-zero correlation with financial metrics |

---

## Data Preprocessing Steps

### 1. Missing Value Handling
| Column | Rate | Strategy | Rationale |
|--------|------|----------|-----------|
| `customer_rating` | 4.0% | Mean imputation | Symmetric, continuous; mean preserves distribution center |
| `discount_rate` | 3.0% | Median imputation | Slight right skew; median is more robust |
| `profit` | 2.0% | Forward fill | Time-ordered data; adjacent values are contextually meaningful |

### 2. Outlier Detection & Removal (IQR Method)
- Applied 1.5x IQR fence to `sales_amount`, `profit`, and `units_sold`
- **3 rows removed:** one extreme sale ($4,500), one large loss (-$800), one bulk order (95 units)
- Winsorization considered but deletion chosen because the outliers represent anomalous event types

### 3. Data Reduction
- **Random sampling (70%):** Reduced from ~597 to ~418 rows for faster prototyping
- **Dimension elimination:** Dropped `unit_price` (linearly derivable from `sales_amount / units_sold`; retaining it introduces multicollinearity)

### 4. Scaling & Discretization
- **Min-Max Scaling** applied to all 5 numeric features (maps to [0, 1])
  - Chosen over Z-score because data is bounded and not strictly Gaussian
- **`sales_amount`** discretized into 4 ordinal bins: Low / Medium / High / Very High
- **`customer_rating`** discretized into: Poor (<=2.5) / Average (2.5-3.5) / Good (>3.5)

---

## Challenges Faced

| Challenge | Decision Made |
|-----------|--------------|
| Extreme $4,500 sale could be a legitimate bulk B2B order | Removed as anomaly for this lab; can be flagged as a feature in future models |
| Forward fill vs. mean for `profit` NaNs | Forward fill chosen - time-series context makes adjacent values more relevant |
| Choosing Min-Max vs. Z-score standardization | Min-Max selected because features have natural boundaries and aren't strictly normal |
| `unit_price` redundancy | Dropped to prevent multicollinearity in future regression models |

---

## Repository Structure

```
MSCS_634_Lab_1/
|
+-- Lab1_DataMining.ipynb          # Main Jupyter notebook (fully executed)
+-- sales_data.csv                 # Raw dataset
+-- sales_data_cleaned.csv         # Cleaned/preprocessed dataset (optional export)
+-- README.md                      # This file
|
+-- screenshots/
    +-- viz_scatter.png            # Scatter: Sales vs. Profit
    +-- viz_line.png               # Line: Monthly sales trend
    +-- viz_bar.png                # Bar: Sales by category & region
    +-- viz_histogram.png          # Histogram: Sales amount distribution
    +-- viz_boxplot.png            # Box plot: Profit by category
    +-- viz_pie.png                # Pie: Revenue share by category
    +-- preproc_outliers.png       # Before/after outlier removal
    +-- stat_central_tendency.png  # Central tendency distributions
    +-- stat_correlation.png       # Correlation heatmap
```

---

## How to Run

```bash
git clone https://github.com/<your-username>/MSCS_634_Lab_1.git
cd MSCS_634_Lab_1
pip install pandas numpy matplotlib seaborn scikit-learn scipy
jupyter notebook Lab1_DataMining.ipynb
```

**Requirements:** Python 3.8+, Jupyter Notebook or JupyterLab

---

*MSCS 634 - Advanced Data Mining | Lab Assignment 1*
