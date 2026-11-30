# PriceWise — Week 1: Explore the Data and Build a First Price Model

Part of my SkillMe remote machine learning internship. This week I explored the **California Housing** dataset
and trained a first regression model to predict house values. I then checked that the model beats a simple baseline.

**Notebook:** [`week1_price_model.ipynb`](week1_price_model.ipynb)

## Results (held-out test set, 20% of the data, `random_state=42`)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline: always predict the average training price | 0.906 (≈ $90,600) | 1.145 | 0.00 |
| **Linear Regression** | **0.533 (≈ $53,300)** | **0.746** | **0.576** |

Linear Regression cuts the average error by **about 41%** compared with the baseline.

### What MAE means in plain words
**MAE (Mean Absolute Error)** is the average size of the prediction error, ignoring whether the guess was too high or too low.
Prices in this dataset are in units of $100,000. An MAE of 0.533 therefore means that
**on average, the model's predicted house value is off by about $53,000.** If you just guess the average price
for every house, you are off by about $91,000 on average.

### Stretch: RMSE and R²
- **RMSE** squares each error before averaging, so it punishes big misses more than MAE does. That is why it is higher than MAE.
- **R²** is the share of the variation in house prices that the model explains. A value of 0.576 means about 58%. The baseline scores 0, because it explains nothing.

## Key observations from the data
1. **Median income is the strongest predictor** of house value (correlation ≈ 0.69). Value rises steadily with income.
2. **House age has only a weak link to price** (correlation ≈ 0.11). Houses of every age span almost the full price range.
3. **Prices are capped at 5.0 ($500,000).** About 4.8% of block groups (992 of 20,640) sit at this cap. The model can't learn
   real prices above $500k, so it underestimates expensive areas. This shows up as a vertical stripe at 5.0 in the predicted-vs-actual chart.

## Charts
| | |
|---|---|
| ![Price histogram](charts/1_price_histogram.png) | ![Value vs income](charts/2_value_vs_income.png) |
| ![Value vs house age](charts/3_value_vs_house_age.png) | ![Feature correlations](charts/4_feature_correlations.png) |
| ![Predicted vs actual](charts/5_predicted_vs_actual.png) | ![MAE comparison](charts/6_mae_baseline_vs_model.png) |

## Method
1. Loaded the data with `fetch_california_housing(as_frame=True)` (20,640 block groups, 8 numeric features, no missing values).
2. Explored it with `describe()`, a histogram of prices, scatter plots and feature correlations.
3. Split it 80/20 into train and test sets (`test_size=0.2, random_state=42`).
4. Baseline: predicted the **training-set** mean price for every test row.
5. Trained `LinearRegression` on the training set only and evaluated it on the test set only.

## Limitations
- House values are capped at $500k, and house age is capped at 52 years.
- The data comes from the 1990 US census, so the prices are far below today's.
- A straight-line model can predict impossible values, such as negative prices. Week 2 will try stronger models and check for overfitting.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook week1_price_model.ipynb   # then Kernel → Restart & Run All
```
The notebook also runs as-is in Google Colab or Kaggle.
