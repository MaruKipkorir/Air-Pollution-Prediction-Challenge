# Air Pollution Prediction Challenge

## Project Overview

This project was developed for the **[Air Pollution Prediction Challenge](https://bitgrit.net/competition/25)** hosted on [BITGRIT](https://www.bitgrit.com/), where the objective is to build a machine learning model that predicts air pollution levels across space and time as accurately as possible.

The task focuses on modeling **spatio-temporal patterns** using geographic coordinates and time-based features to forecast unseen pollution measurements.

---

## Objective

Given historical observations and contextual features, the goal is to:

> Predict future air pollution levels at specific locations and times.

Submissions are evaluated using:

$$
{Score} = \exp(-\text{RMSE}/100)
$$

Where:

* RMSE = Root Mean Squared Error
* 100 = scaling factor

Higher score → Better performance.

---

### Dataset Description

The dataset contains real-world air quality measurements from monitoring stations worldwide.

### Files

* `train.csv` — Training data (includes target)
* `test.csv` — Test data (no target, used for prediction)
* `submission_example.csv` — Example submission format

---

## Data Dictionary

| Feature           | Description                                      |
| ----------------- | ------------------------------------------------ |
| `id`              | Unique identifier for each observation           |
| `latitude`        | Geographic latitude (deterministically jittered) |
| `longitude`       | Geographic longitude (detinistically jittered)   |
| `day_of_year`     | Day of year (1–365)                              |
| `day_of_week`     | Day of week (0=Monday, 6=Sunday)                 |
| `hour`            | Hour of day (0–23)                               |
| `month`           | Month (1–12)                                     |
| `pollution_value` | Target variable (air pollution level)            |

---


## Data Preparation & Feature Engineering

### 1️⃣ Reverse Geocoding: Enriching Spatial Context

Raw latitude and longitude coordinates were enriched using reverse geocoding via **OpenStreetMap** through the **Nominatim** API (accessed using `geopy`).

For each `(latitude, longitude)` pair, the following location attributes were extracted:

* `country`
* `state` (or `region`)
* `city`

#### Implementation Details

* Coordinates were rounded to 4 decimal places before querying to reduce duplicate API calls.
* A local cache dictionary was used to store previously resolved coordinates.  
* Extracted mappings were saved and reloaded from CSV to avoid repeated API calls.

This step transforms raw coordinates into meaningful geopolitical features, allowing the model to capture regional pollution patterns.

---

### 2️⃣ Target Cleaning & Outlier Handling

Initial inspection of the target variable (`pollution_value`) revealed:

* Heavy right skew
* Extreme high-value outliers
* Maximum value significantly larger than the 75th percentile

To reduce noise and improve model stability:

* Observations above the **95th percentile** were removed.
* Rows with missing values were dropped.
* Observations with latitude < -60 were removed (sparse extreme southern regions).

This reduces extreme variance while preserving the majority distribution structure.

---

### 3️⃣ Rare Category Handling

High-cardinality categorical variables (`country`, `city`) were regularized to prevent:

* Overfitting to rare regions
* Sparse category noise
* Poor generalization

#### Strategy

* Countries with < 3 occurrences were grouped into `"Other"`.
* Cities with < 3 occurrences were grouped into `"Other"`.

This improves statistical reliability of categorical splits.

---

### 4️⃣ Binary Urban Indicator

A new feature:

```
is_city
```

Defined as:

* `1` if a city name exists
* `0` otherwise

This allows the model to distinguish:

* Urban measurement stations
* Rural / remote monitoring points

Urban environments typically exhibit different pollution dynamics.

---

### 5️⃣ Multi-Resolution Spatial Encoding with H3

To capture spatial dependencies at multiple geographic scales, hexagonal indexing was implemented using **H3**.

For each observation, latitude/longitude were converted into H3 hexagonal cells at resolutions:

* `h3_cell_2`
* `h3_cell_3`
* `h3_cell_4`
* `h3_cell_5`
* `h3_cell_6`
* `h3_cell_7`

### Why H3?

H3 provides:

* Hierarchical spatial partitioning
* Equal-area hexagonal tiling
* Better spatial continuity than square grids
* Multi-scale geographic aggregation

Lower resolutions capture:

* Continental / regional effects

Higher resolutions capture:

* Local urban micro-patterns

This allows the model to learn spatial structure across multiple granularities simultaneously.

---

### 6️⃣ Missing Value Handling

* `state` → filled with `"no_state"`
* `city` → filled with `"not_city"`

This ensures:

* No null categorical values
* Compatibility with CatBoost categorical handling

---

### Final Feature Set:

#### Numerical Features

* `latitude`
* `longitude`
* `month`
* `day_of_week`
* `hour`
* `is_city`

#### Categorical Features

* `country`
* `state`
* `city`
* `h3_cell_2`
* `h3_cell_3`
* `h3_cell_4`
* `h3_cell_5`
* `h3_cell_6`
* `h3_cell_7`

The final feature space captures:

* Raw spatial position
* Administrative geography
* Urban context
* Multi-scale spatial structure
* Temporal seasonality
* Daily pollution cycles

---

Excellent — this is a properly structured stacked ensemble. Below is a professional, technically precise README section describing your modeling pipeline.

You can paste this under:

---

# Modeling Strategy

## Overview

The final solution is a **two-level stacked ensemble** combining multiple gradient boosting models and a bagging model.

All base learners were individually tuned using **Optuna**, ensuring each model operated near its optimal hyperparameter configuration before ensembling.

The full pipeline consists of:

1. Base Models (Level 1)
2. Out-of-Fold (OOF) Prediction Generation
3. Meta-Learner (Level 2 Stacking Model)
4. Final Submission Generation

---

## Level 1 — Base Models

Four diverse regression models were trained:

### 1️⃣ XGBoost

``` python
{   
    'n_estimators': 1000, 
    'max_depth': 13, 
    'learning_rate': 0.0013021637814754526, 
    'min_child_weight': 5, 
    'gamma': 0.27046609117513437, 
    'reg_alpha': 6.129343259479867e-08, 
    'reg_lambda': 1.3184236324863785e-06
}
```

---

### 2️⃣ LightGBM

``` python
{   
    'n_estimators': 2374, 
    'max_depth': 2, 
    'learning_rate': 0.22514554393315261, 
    'num_leaves': 166, 
    'min_child_samples': 9, 
    'min_child_weight': 5.623672069697973, 
    'reg_alpha': 2.2190160400898153, 
    'reg_lambda': 0.18192015049141133, 
    'verbose': -1
}
```
---

### 3️⃣ CatBoost

``` python
{   
    'iterations': 2132, 
    'depth': 4, 
    'learning_rate': 0.0010031270670361264, 
    'l2_leaf_reg': 7.315199172567228e-08,
    'random_strength': 9.677354779973696, 
    'bagging_temperature': 4.099384950767742, 
    'border_count': 39, 
    'verbose': False
}
```

---

### 4️⃣ Random Forest

``` python
{   
    'n_estimators': 676, 
    'max_depth': 5, 
    'min_samples_split': 15, 
    'min_samples_leaf': 10, 
    'max_features': 'sqrt', 
    'bootstrap': True
}
```

---

## Categorical Encoding Strategy

Although CatBoost can natively handle categorical variables, for stacking consistency all categorical columns were encoded using:

**Target Encoding** (`category_encoders.TargetEncoder`)

Key detail:

* Encoding was performed **inside each fold** to prevent target leakage.
* Encoder fitted only on training fold.
* Validation fold transformed using fitted encoder.
* Test predictions averaged across folds.

This preserves proper cross-validation integrity.

---

## Cross-Validation & OOF Predictions

A 5-fold **KFold** strategy was used:

* `shuffle=True`
* `random_state=2`

For each fold:

1. Train base model on fold training set
2. Predict on validation fold → store OOF predictions
3. Predict on test set → average across folds

This produces:

* `oof_preds` → shape (n_train, 4)
* `test_preds` → shape (n_test, 4)

These predictions form the meta-level dataset.

---

## Level 2 — Stacking (Meta-Learner)

The meta-training dataset consists of:

| Feature | Description                        |
| ------- | ---------------------------------- |
| xgb     | OOF predictions from XGBoost       |
| lgbm    | OOF predictions from LightGBM      |
| cat     | OOF predictions from CatBoost      |
| rf      | OOF predictions from Random Forest |

The meta-learner is:

**XGBoost (max_depth=2)**

A shallow tree was intentionally selected to:

* Prevent overfitting
* Learn optimal weighted combinations
* Capture nonlinear interactions between base learners

---

## Cross-Validated Performance

5-fold RMSE (meta-level):

```
RMSE ≈ 9.006
```

Competition metric:

$$ exp(-RMSE/100) $$


Final score:

```
0.91387
```

---

## Final Training & Submission

After validation:

1. Meta-model trained on full OOF dataset
2. Predictions generated on stacked test features
3. Submission file created:

```csv
id, pollution_value
```
This approach had a score of **0.88**