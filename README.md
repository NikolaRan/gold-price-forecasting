# Gold Price Forecasting: SARIMA vs LSTM vs CNN vs Random Forest

Predicting the **end-of-day gold price (`Close`)** from daily market data, and comparing a classical statistical model against neural networks and a tree-based ensemble on the same train/validation/test split.

## Dataset

Daily gold price data with the following columns:

| Column | Meaning |
|--------|---------|
| `Date` | Trading day (used as the time index) |
| `Open` | Price at the start of the day |
| `High` | Highest price of the day |
| `Low` | Lowest price of the day |
| `Close` | Price at the end of the day (**target**) |
| `Volume` | Trading volume |

**Preprocessing:** missing values removed, `Date` converted to datetime, sorted chronologically and set as the index. The same Train / Validation / Test split is used for every model so results are comparable.

## Models

### SARIMA
- Series analysis showed a strong **upward trend**, seasonality, and **heteroskedasticity** (volatility rises sharply from the second half of 2020), so the series is non-stationary.
- First-order differencing (`d = 1`) removes the trend; `D = 1`, `s = 5` (weekly seasonality, 5 trading days).
- `p, q, P, Q` chosen via **Grid Search** using **AIC**.

### LSTM (Keras / TensorFlow)
- Data scaled with `MinMaxScaler`, windowed into sequences.
- **Univariate** (Close only, window = 30) and **multivariate** (all 5 features, window = 50).
- 3-layer LSTM, Adam (lr = 0.001), MSE loss, MAE metric.
- `EarlyStopping` (patience 20, `restore_best_weights=True`) and `ReduceLROnPlateau` (factor 0.5, patience 8).

### 1D CNN (Keras)
- Same preprocessing as the univariate LSTM (window = 30, 1 feature).
- 4-layer `Conv1D` network, Adam (lr = 0.0001), MSE loss, RMSE metric.
- `ModelCheckpoint` keeps the best weights, up to 100 epochs.

### Random Forest
- Uses all columns, shifted by one day (`shift(1)`) so that day *t* is predicted only from day *t-1* data (no look-ahead leakage).
- Hyperparameters tuned with Grid Search + `TimeSeriesSplit` (5 splits) to preserve time order.
- Best params: `n_estimators=100`, `max_depth=12`, `max_features=0.8`, `min_samples_split=10`, `min_samples_leaf=1`.

## Results (Test set)

| Model | MAE | MSE | RMSE |
|-------|----:|----:|-----:|
| SARIMA | 4.911 | 31.962 | 5.651 |
| LSTM (univariate) | 0.551 | 0.523 | 0.723 |
| LSTM (multivariate) | 0.561 | 0.554 | 0.744 |
| **CNN** | **0.525** | **0.496** | **0.704** |
| Random Forest | 0.571 | 0.599 | 0.774 |

## Key Takeaways

- **CNN performed best** on all three metrics, followed by the univariate LSTM.
- Adding more input features did **not** help the LSTM: the univariate model beat the multivariate one.
- **Random Forest** was slightly behind the neural networks.
- **SARIMA** performed far worse (error roughly 10x higher). Its forecast is an almost linear, slowly rising trend that misses the real volatility of the test period.

## Possible Improvements

- **SARIMA:** model **log returns** instead of raw prices to stabilize variance, and use **rolling 1-step-ahead** forecasting so the model updates with new data at each step.
- **LSTM / CNN:** deeper architectures, more neurons/filters, more advanced architectures.
- **Random Forest:** wider hyperparameter search and more trees.
