# W1D4: Exploratory Data Analysis (EDA) — Titanic Dataset

## 5 Key Observations

1. **Dataset Size:** The dataset contains 891 rows (passengers) and 15 columns mixing numeric, categorical, and boolean data types.
2. **Missing Values:** `deck` has the highest missing count (688 missing out of 891), followed by `age` (177 missing) and `embark_town` (2 missing).
3. **Survival Rate:** The mean of the `survived` column is `0.38`, showing that only 38% of passengers in this dataset survived.
4. **Fare Skewness:** Ticket fares range from `0.00` to `512.33`, with a median of `14.45` and a mean of `32.20`, indicating a strong right skew caused by luxury first-class tickets.
5. **Strongest Correlations:** `pclass` and `fare` have a strong negative correlation (`-0.55`), confirming that 1st-class tickets (lower class number) cost significantly more.

## EDA Narrative

An exploratory analysis of the Titanic dataset (891 records, 15 features) reveals clear patterns in passenger demographics, ticket pricing, and survival rates. Overall, passenger survival stood at 38%, with passenger class (`pclass`) and `fare` showing notable relationships with survival outcomes. The age distribution is roughly bell-shaped around a median of 28 years, while ticket fares are heavily right-skewed, with most passengers paying under 35 units and a small subset paying over 500.

Several suspicious anomalies and data quality issues stand out. First, a minimum `fare` of `0.00` appears for multiple passengers, which likely represents complimentary crew/staff tickets or missing price entries recorded as zero rather than `NaN`. Second, the dataset contains redundant columns (`survived` vs. `alive`, `pclass` vs. `class`, and `embarked` vs. `embark_town`) that duplicate the exact same information.

Before building any machine learning model, three fixes are required: drop the `deck` column due to over 77% missing data, impute missing `age` values using the median grouped by passenger class, and remove duplicate columns to prevent multicollinearity.
