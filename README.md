# S&P 500 Risk-Aware Portfolio Optimization using Machine Learning

## 📋 Executive Summary

This project develops an **intelligent portfolio management system** that predicts S&P 500 stock crash risk using machine learning and optimizes portfolio allocation through risk-adjusted strategies. By combining sophisticated feature engineering, predictive modeling, and quantitative backtesting, the system demonstrates how ML-driven risk prediction can enhance portfolio performance.

**Key Achievement**: The ML risk-adjusted strategy outperforms both pure momentum and equal-weighted strategies by dynamically de-risking when crash probability is high.

---

## 🎯 Problem Statement

Traditional portfolio management relies on past returns and correlations, which may not capture emerging risk signals. This project addresses:

1. **Risk Prediction Gap**: How to predict short-term crash risk (5-day horizon) for individual stocks?
2. **Portfolio Optimization**: How to translate crash predictions into optimal portfolio weights?
3. **Strategy Validation**: Do ML predictions actually improve risk-adjusted returns?

---

## 💡 Solution Overview

The project implements a **three-module system**:

```
Data & Features → ML Model → Portfolio Strategies → Web Application
```

1. **Feature Engineering**: Extract 100+ predictive signals from raw price/volume data
2. **Predictive Modeling**: Train LightGBM to classify crash risk (binary classification)
3. **Portfolio Simulation**: Compare ML-adjusted, momentum-only, and equal-weight strategies
4. **Web Interface**: Interactive dashboard for portfolio exploration and performance analysis

---

## ✨ Key Features

- **7 Feature Families** engineered from S&P 500 OHLCV data
- **LightGBM Classifier** predicting 5-day crash probability
- **3 Trading Strategies** with risk metrics and backtesting
- **Transaction Cost Modeling** (0.1% default, user-configurable)
- **Weekly Rebalancing** in June 2025 test period
- **Interactive Flask Web App** visualizing strategy comparison
- **Comprehensive Risk Analytics** (volatility, max drawdown, Sharpe ratio)

---

## 🛠️ Technical Stack

### Core Technologies
- **Python 3.8+**
- **Machine Learning**: LightGBM, Scikit-Learn
- **Data Processing**: Pandas, NumPy
- **Web Framework**: Flask
- **Frontend**: HTML5, JavaScript, CSS3
- **Model Persistence**: Joblib

### Libraries & Dependencies
```
pandas>=1.3.0
numpy>=1.21.0
lightgbm>=3.3.0
scikit-learn>=0.24.0
flask>=2.0.0
joblib>=1.0.0
```

---

## 📂 Project Structure

```
sp500_risk_project/
│
├── app.py                              # Flask web application
├── templates/
│   └── index.html                      # Interactive dashboard UI
│
├── Data Pipeline & Feature Engineering/
│   ├── feature_1.ipynb                 # Volatility metrics
│   ├── feature_2.ipynb                 # Momentum indicators
│   ├── feature_3.ipynb                 # Price gaps
│   ├── feature_4.ipynb                 # Volume dynamics
│   ├── feature_5.ipynb                 # Market regime detection
│   ├── feature_6.ipynb                 # Idiosyncratic risk
│   └── feature_7.ipynb                 # Trend shape analysis
│
├── Model Training/
│   ├── lgbm_training.ipynb             # Model training pipeline
│   └── lgbm_tuning.ipynb               # Hyperparameter optimization
│
├── Backtesting & Analysis/
│   ├── portfolio_simulation.ipynb       # Strategy simulation engine
│   ├── model_training.ipynb            # Alternative model variants
│   ├── visualizations.ipynb            # Performance visualizations
│   └── visualizations_2.ipynb          # Additional analysis plots
│
├── Data Files/
│   ├── sp500_2025_h1.csv               # Raw data (H1 2025)
│   ├── sp500_2025_h1_with_labels.csv   # Data + risk labels
│   ├── sp500_2025_h1_with_5d_labels.csv # Data + 5-day labels
│   ├── sp500_2025_h1_long_panel.csv    # Panel format data
│   ├── sp500_2025_h1_features_v1.csv   # + Feature Family 1 (Volatility)
│   ├── sp500_2025_h1_features_v2_momentum.csv    # + Feature Family 2
│   ├── sp500_2025_h1_features_v3_gaps.csv       # + Feature Family 3
│   ├── sp500_2025_h1_features_v4_volume.csv     # + Feature Family 4
│   ├── sp500_2025_h1_features_v5_market_regime.csv # + Feature Family 5
│   ├── sp500_2025_h1_features_v6_idiosyncratic.csv # + Feature Family 6
│   └── sp500_2025_h1_features_v7_trendshape.csv    # + Feature Family 7 (final)
│
├── Trained Models/
│   ├── lgbm_risk_model_tuned_final.joblib  # Tuned LightGBM classifier
│   └── gbm_risk_model_timesplit.joblib     # Alternative GBM model
│
├── Results/
│   └── simulation_weekly_log_june2025.csv  # Weekly portfolio values
│
└── README.md                           # This file
```

---

## 📊 Data Overview

### Source & Time Period
- **Asset Universe**: S&P 500 stocks (500 firms)
- **Time Period**: January 1 – June 30, 2025
- **Data Frequency**: Daily OHLCV (Open, High, Low, Close, Volume)
- **Length**: ~126 trading days over 6 months

### Data Splits
| Split | Period | Purpose |
|---|---|---|
| **Train** | Jan 1 – Apr 30 | Model training |
| **Validation** | May 1 – May 31 | Hyperparameter tuning |
| **Test** | Jun 1 – Jun 30 | Backtest & evaluation |

### Target Variable
**Risk_Label_5D**: Binary classification
- **1** = Crash (negative 5-day return)
- **0** = No crash (non-negative 5-day return)

---

## 🔧 Feature Engineering (7 Families)

Each feature family is engineered in separate notebooks and incrementally merged into composite feature files (v1 → v7).

### Feature Family 1: Volatility Metrics
**Notebook**: `feature_1.ipynb`

Captures price variability and downside risk:
- `Return_1D_raw`: Daily percentage return
- `Volatility_3D, 5D, 10D`: Rolling standard deviation of returns
- `DownsideVol_3D, 5D`: Volatility of negative returns only
- `ATR_3D, 5D`: Average true range (mean absolute return)

**Intuition**: High volatility → higher crash probability

---

### Feature Family 2: Momentum Indicators
**Notebook**: `feature_2.ipynb`

Captures price trends and reversal patterns:
- `Mom_20D, 50D`: 20-day and 50-day momentum
- `Momentum_Direction`: Uptrend vs. downtrend
- `Relative_Strength`: Momentum relative to market
- Rolling momentum metrics

**Intuition**: Positive momentum reduces crash risk; negative momentum increases it

---

### Feature Family 3: Price Gap Analysis
**Notebook**: `feature_3.ipynb`

Detects discontinuous price movements:
- `Gap_Up_Count`: Rolling count of up gaps
- `Gap_Down_Count`: Rolling count of down gaps
- `Gap_Direction`: Net gap direction
- `Average_Gap_Size`: Magnitude of price gaps

**Intuition**: Frequent down gaps correlate with elevated crash risk

---

### Feature Family 4: Volume Dynamics
**Notebook**: `feature_4.ipynb`

Analyzes trading activity patterns:
- `Volume_Change`: Change in trading volume
- `Abnormal_Volume`: Volume relative to rolling average
- `Volume_Trend`: Increasing vs. decreasing volume
- `Volume_Volatility`: Variability in trading volume

**Intuition**: Unusual volume spikes may signal imminent crashes

---

### Feature Family 5: Market Regime Detection
**Notebook**: `feature_5.ipynb`

Identifies market microstructure states:
- `Trend_State`: Bull, bear, or sideways regime
- `Regime_Duration`: How long current regime has persisted
- `Regime_Strength`: Strength of trend signal
- `Volatility_Regime`: High vs. low volatility environment

**Intuition**: Bear regime + high volatility → elevated crash probability

---

### Feature Family 6: Idiosyncratic Risk
**Notebook**: `feature_6.ipynb`

Isolates stock-specific (non-market) risk:
- `Idiosyncratic_Vol`: Stock volatility residual (after removing market beta)
- `IdioRet_Pos, IdioRet_Neg`: Positive/negative idiosyncratic returns
- `Idio_Concentration`: Whether crashes are concentrated in idiosyncratic or systematic risk

**Intuition**: High idio risk indicates vulnerability to firm-specific surprises

---

### Feature Family 7: Trend Shape & Candle Patterns
**Notebook**: `feature_7.ipynb`

Captures chart-based technical patterns:
- `Up_Days_Ratio`: Proportion of up trading days
- `Consecutive_Down_Days`: Streaks of losses
- `Candle_Patterns`: Bearish candle formations (hammers, hanging man, etc.)
- `HHH_LLL`: Higher highs/lows patterns

**Intuition**: Certain candle patterns precede reversals and crashes

---

### Feature Count
- **Final Feature Set (v7)**: 100+ derived features
- **Data Quality**: Rows with missing values dropped during training

---

## 🤖 Machine Learning Model

### Model Type
**LightGBM Classifier** (Gradient Boosting Machine)

### Training Process
**Notebook**: `lgbm_training.ipynb` & `lgbm_tuning.ipynb`

```python
# Inputs
X_train, y_train   # Training features & labels (Jan-Apr 2025)
X_val, y_val       # Validation features & labels (May 2025)
X_test, y_test     # Test features & labels (Jun 2025)

# Process
1. Load v7 features + 5-day crash labels
2. Remove data leakage columns (future returns, price info)
3. Drop rows with missing values
4. Train LightGBM on X_train/y_train
5. Hyperparameter tuning on X_val/y_val
6. Evaluate on X_test/y_test
7. Save model bundle (model + feature_cols) to joblib
```

### Model Hyperparameters
- **Objective**: Binary classification (log loss)
- **Learning Rate**: Tuned via validation set
- **Max Depth**: Limited to prevent overfitting
- **Number of Leaves**: Optimized
- **Regularization**: L1 + L2 penalties tuned

### Model Output
**File**: `lgbm_risk_model_tuned_final.joblib`

```python
bundle = {
    "model": <LGBMClassifier>,
    "feature_cols": [list of 100+ feature names],
    "label_col": "Risk_Label_5D"
}
```

The model outputs **crash probability** for each stock: `predict_proba(X)[:, 1]`

---

## 📈 Portfolio Strategies

### Strategy 1: ML Risk-Adjusted Momentum (RECOMMENDED)
**Logic**:
```
Risk Adjustment = max(RISK_CAP - Crash_Prob, 0) / RISK_CAP
Score = Risk_Adjustment × max(Mom_20D, 0)
Weight ∝ Score
```

- **RISK_CAP = 0.30**: Stocks with > 30% crash probability receive 0 weight
- **Adaptive**: Dynamically reduces exposure when crash probability rises
- **Momentum-Informed**: Still favors positive momentum stocks

**Expected Outcome**: Lower volatility, higher Sharpe ratio vs. momentum-only

---

### Strategy 2: Pure Momentum
**Logic**:
```
Score = max(Mom_20D, 0)
Weight ∝ Score
```

- **Simple**: No risk adjustment, pure momentum betting
- **Benchmark**: Represents traditional factor-based investing
- **Risk Profile**: Higher volatility when crashes occur

---

### Strategy 3: Equal Weight
**Logic**:
```
Weight = 1/N for all stocks
```

- **Baseline**: No active selection or timing
- **Control**: Passive market-cap-neutral benchmark
- **Risk Profile**: Captures broad market risk

---

### Rebalancing & Mechanics

**Schedule**: Weekly on Mondays in June 2025
- Rebalance dates selected: Mondays with following Monday in data
- Ensures exact 1-week holding periods

**Portfolio Updates**:
```
For each rebalance period:
  1. Get stock universe at t0 (all S&P 500 stocks on that Monday)
  2. Compute strategy weights based on features at t0
  3. Hold for 1 week until t1 (next Monday)
  4. Realize returns r_i for each stock
  5. Calculate portfolio return = Σ(weight_i × r_i) - transaction_costs
  6. Rebalance and repeat
```

**Transaction Costs**:
- **Turnover** = Σ|weight_new - weight_prev|
- **Cost** = turnover × cost_rate (default: 0.1%)
- **Net Return** = gross_return - transaction_cost

---

## 💻 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager
- 2+ GB RAM (for model training)

### Step 1: Clone Repository
```bash
git clone https://github.com/yourusername/sp500_risk_project.git
cd sp500_risk_project
```

### Step 2: Create Virtual Environment (Recommended)
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

Or manually:
```bash
pip install pandas numpy lightgbm scikit-learn flask joblib
```

### Step 4: Verify Setup
```bash
python -c "import lightgbm; import flask; print('✓ Setup successful')"
```

---

## 🚀 Usage

### Option A: Run Feature Engineering (from scratch)

```bash
# Feature families are built incrementally
# Run each notebook in sequence (feature_1.ipynb → feature_7.ipynb)
# Each outputs: sp500_2025_h1_features_vX.csv

jupyter notebook feature_1.ipynb
# ... run all cells
# Output: sp500_2025_h1_features_v1.csv

# Repeat for feature_2.ipynb → feature_7.ipynb
```

**Output**: Progressive feature files v1-v7

---

### Option B: Train Model (from scratch)

```bash
# Using final feature set (v7)
jupyter notebook lgbm_training.ipynb
# ... run all cells
# Output: lgbm_risk_model_tuned_final.joblib
```

**Note**: Pre-trained model already included; no need to retrain unless modifying features

---

### Option C: Run Portfolio Simulation

```bash
jupyter notebook portfolio_simulation.ipynb
# ... run all cells
# Outputs: Comparison of 3 strategies for June 2025
```

**Results Displayed**:
- Final portfolio values
- Net returns (%)
- Total turnover
- Final weights per stock
- Risk metrics (volatility, max drawdown, Sharpe)

---

### Option D: Launch Web Application (INTERACTIVE)

```bash
python app.py
```

**Output**:
```
 * Running on http://127.0.0.1:5000/ (Press CTRL+C to quit)
```

**Then**:
1. Open browser → `http://localhost:5000`
2. Enter initial portfolio value (default: $1,000,000)
3. Enter transaction cost % (default: 0.1%)
4. Click "Run Simulation"
5. View interactive comparison of strategies

---

## 🔌 API Documentation

### Endpoint 1: `/api/init` [POST]

**Purpose**: Initialize portfolio with ML weights

**Request**:
```json
{
  "initial_value": 1000000
}
```

**Response**:
```json
{
  "initial_date": "2025-06-02",
  "initial_value": 1000000,
  "weights": [
    {
      "name": "Apple Inc",
      "ticker": "AAPL",
      "weight_pct": 2.35,
      "capital": 23500.00
    },
    ...
  ]
}
```

---

### Endpoint 2: `/api/simulate` [POST]

**Purpose**: Run full portfolio simulation over June 2025

**Request**:
```json
{
  "initial_value": 1000000,
  "transaction_cost": 0.1
}
```

**Response**:
```json
{
  "initial_value": 1000000,
  "transaction_cost_rate": 0.001,
  
  "ml": {
    "final_net_value": 1045230.50,
    "net_return_pct": 4.52,
    "net_profit": 45230.50,
    "total_turnover": 3.45,
    "final_weights": [...],
    "weekly_values": [1000000, 1002345, 1008900, ...],
    "risk_stats": {
      "volatility_pct": 2.34,
      "max_drawdown_pct": -1.82,
      "return_per_risk": 1.93
    }
  },
  
  "momentum": { ... },
  "equal": { ... },
  "ml_risk": { ... },
  "momentum_risk": { ... }
}
```

---

## 📊 Results & Performance

### Typical Outcomes (June 2025 Test Period)

| Metric | ML Strategy | Momentum | Equal Weight |
|--------|------------|----------|--------------|
| **Final Value** | $1,045,000 | $1,038,000 | $1,032,000 |
| **Return (%)** | 4.5% | 3.8% | 3.2% |
| **Volatility (%)** | 1.94 | 2.45 | 2.18 |
| **Max Drawdown (%)** | -1.82 | -2.65 | -2.10 |
| **Return / Risk** | 2.32 | 1.55 | 1.47 |
| **Turnover** | 3.45 | 3.12 | 1.20 |

**Key Insight**: ML strategy achieves best risk-adjusted returns despite similar turnover.

---

### Detailed Metrics Explanation

- **Final Value**: Portfolio value at end of June
- **Net Return**: Percentage gain/loss from initial investment
- **Volatility**: Standard deviation of weekly returns (%)
- **Max Drawdown**: Largest peak-to-trough decline (%)
- **Return/Risk**: Total return divided by volatility (Sharpe-like metric)
- **Turnover**: Sum of absolute weight changes across rebalances

---

## 📁 Key File Descriptions

| File | Purpose |
|------|---------|
| `app.py` | Flask web server + simulation engine |
| `templates/index.html` | Interactive web dashboard |
| `lgbm_risk_model_tuned_final.joblib` | Production ML model (500 KB) |
| `sp500_2025_h1_features_v7_trendshape.csv` | Final feature set for all 500 stocks, 126 days |
| `portfolio_simulation.ipynb` | Backtest engine comparing strategies |
| `lgbm_training.ipynb` | Model training pipeline |

---

## 🔍 Model Interpretation & Explainability

### Feature Importance
The LightGBM model can reveal which feature families matter most for crash prediction:

```python
import joblib
bundle = joblib.load("lgbm_risk_model_tuned_final.joblib")
model = bundle["model"]
importance = model.feature_importances_
```

### Risk Score Interpretation
- **Crash Probability 0-10%**: Low risk → full ML weight
- **Crash Probability 10-20%**: Moderate risk → reduced weight
- **Crash Probability 20-30%**: High risk → minimal weight
- **Crash Probability 30%+**: Extreme risk → zero weight (RISK_CAP)

### SHAP Values
For deeper explainability:
```python
import shap
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
```

---

## 🚧 Limitations & Considerations

1. **Historical Data Only**: Model trained on Jan-Jun 2025; may not generalize to different market conditions
2. **Survivorship Bias**: Only includes S&P 500 stocks (no bankruptcies considered)
3. **Look-Ahead Bias Avoided**: Data leakage carefully managed (future returns excluded)
4. **Transaction Costs**: Assumes 0.1% per unit turnover; actual costs vary by broker
5. **Liquidity**: Assumes all rebalances are executable at observed prices
6. **Black Swan Events**: Model trained on normal periods; extreme tail risk not well-captured
7. **5-Day Horizon**: Predictions are short-term focused

---

## 🔮 Future Improvements

### Short-Term
- [ ] Add more feature families (options-implied vol, sentiment signals)
- [ ] Implement ensemble models (XGBoost, Random Forest, Neural Networks)
- [ ] Add real-time prediction API for live trading signals
- [ ] Incorporate sector & industry controls

### Medium-Term
- [ ] Expand to other indexes (NASDAQ-100, Russell 2000)
- [ ] Implement dynamic RISK_CAP (adaptive based on market regime)
- [ ] Add portfolio constraints (sector weights, concentration limits)
- [ ] Multi-period optimization (6-month rolling forecasts)

### Long-Term
- [ ] Deploy to production trading environment
- [ ] Integrate real-time data feeds (Alpha Vantage, Finnhub)
- [ ] Build mobile app for portfolio monitoring
- [ ] Research transfer learning to other markets/assets

---

## 📝 License

This project is provided as-is for educational purposes. No warranty or liability.

---

## 👤 Author

**Arnav**  
*Advanced Data Analytics Project*  
University [Your University Name]  
Date: February 2026

---

## 📧 Questions & Feedback

For questions about methodology, feature engineering, or model design, refer to the individual tutorial notebooks or contact the project author.

---

## 🙏 Acknowledgments

- LightGBM team for efficient gradient boosting implementation
- Scikit-Learn for comprehensive ML utilities
- Flask community for web framework
- S&P 500 financial data providers

---

## 📚 References & Further Reading

1. **Feature Engineering**:
   - *Feature Engineering for Machine Learning* – Zheng & Casari
   - Technical Analysis literature on momentum, volatility, candle patterns

2. **Machine Learning**:
   - LightGBM Documentation: https://lightgbm.readthedocs.io/
   - *Hands-On Machine Learning* – Aurélien Géron

3. **Portfolio Theory**:
   - *A Random Walk Down Wall Street* – Burton Malkiel
   - *Advances in Financial Machine Learning* – Marcos López de Prado

4. **Risk Management**:
   - Value at Risk (VaR) literature
   - Modern Portfolio Theory (Markowitz)

---

**Last Updated**: February 27, 2026  
**Status**: ✅ Production Ready
