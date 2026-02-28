from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os

# -----------------------------
# CONFIG
# -----------------------------
FEATURE_FILE = "sp500_2025_h1_features_v7_trendshape.csv"  # adjust if needed
MODEL_FILE = "lgbm_risk_model_tuned_final.joblib"
RISK_CAP = 0.30

app = Flask(__name__)

# -----------------------------
# LOAD DATA & MODEL ON STARTUP
# -----------------------------
if not os.path.exists(FEATURE_FILE):
    raise FileNotFoundError(f"Feature file not found: {FEATURE_FILE}")

if not os.path.exists(MODEL_FILE):
    raise FileNotFoundError(f"Model file not found: {MODEL_FILE}")

df = pd.read_csv(FEATURE_FILE)
df["Date"] = pd.to_datetime(df["Date"])

bundle = joblib.load(MODEL_FILE)
model = bundle["model"]
feature_cols = bundle["feature_cols"]
label_col = bundle.get("label_col", "Risk_Label_5D")

missing_features = [c for c in feature_cols if c not in df.columns]
if missing_features:
    raise ValueError(f"Missing features in data: {missing_features}")

# Filter June 2025 data
june = df[(df["Date"] >= "2025-06-01") & (df["Date"] <= "2025-06-30")].copy()

# Precompute risk probabilities for June (not strictly necessary but cheap)
X_june = june[feature_cols]
june["RiskProb"] = model.predict_proba(X_june)[:, 1]

# Rebalance dates: Mondays in June that have a following Monday in the data
all_dates = sorted(df["Date"].unique())
june_dates = sorted(june["Date"].unique())
rebal_dates = []
for d in june_dates:
    if d.weekday() == 0:  # Monday
        next_monday = d + pd.Timedelta(days=7)
        if next_monday in all_dates:
            rebal_dates.append(d)

if len(rebal_dates) < 2:
    raise ValueError("Not enough rebalance dates found for June 2025.")


# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def risk_adjusted_momentum_weights(sub):
    """
    ML strategy: risk-adjusted momentum.
    score_i = risk_adjustment * positive_momentum
    weight_i ∝ score_i
    """
    sub = sub.copy()
    X = sub[feature_cols]
    probs = model.predict_proba(X)[:, 1]
    sub["RiskProb"] = probs

    # Risk adjustment: 1 for zero risk, 0 for risk >= RISK_CAP
    risk_adj = np.maximum(RISK_CAP - probs, 0.0) / RISK_CAP

    # Positive 20D momentum
    mom = sub["Mom_20D"].fillna(0.0).values
    mom_pos = np.maximum(mom, 0.0)

    scores = risk_adj * mom_pos
    if scores.sum() <= 0:
        w = np.ones_like(scores) / len(scores)
    else:
        w = scores / scores.sum()

    return w, sub


def momentum_weights(sub):
    """
    Momentum strategy: pure positive 20D momentum.
    score_i = max(Mom_20D, 0)
    weight_i ∝ score_i, or equal if all zero.
    """
    sub = sub.copy()
    mom = sub["Mom_20D"].fillna(0.0).values
    mom_pos = np.maximum(mom, 0.0)
    if mom_pos.sum() <= 0:
        w = np.ones_like(mom_pos) / len(mom_pos)
    else:
        w = mom_pos / mom_pos.sum()
    return w, sub


def equal_weights(sub):
    """
    Equal-weight strategy: all stocks receive equal weights.
    """
    sub = sub.copy()
    n = len(sub)
    w = np.ones(n) / n
    return w, sub


def compute_risk_stats(weekly_values):
    """
    Given a sequence of portfolio net values over time:
      - compute weekly returns
      - volatility of weekly returns (as %)
      - max drawdown (as %)
      - return per unit risk (total_return_decimal / vol_decimal)
    """
    vals = np.array(weekly_values, dtype=float)
    if len(vals) < 2:
        return {
            "volatility_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "return_per_risk": None,
        }

    # Weekly returns in decimal
    rets = vals[1:] / vals[:-1] - 1.0
    vol = float(np.std(rets))  # decimal

    # Max Drawdown
    peak = vals[0]
    max_dd = 0.0
    for v in vals:
        if v > peak:
            peak = v
        dd = v / peak - 1.0
        if dd < max_dd:
            max_dd = dd

    total_ret = vals[-1] / vals[0] - 1.0
    if vol > 0:
        ret_per_risk = float(total_ret / vol)
    else:
        ret_per_risk = None

    return {
        "volatility_pct": float(round(vol * 100.0, 4)),
        "max_drawdown_pct": float(round(max_dd * 100.0, 4)),
        "return_per_risk": None if ret_per_risk is None else float(round(ret_per_risk, 4)),
    }


def run_simulation(initial_value: float, cost_rate: float):
    """
    Run portfolio simulation over June 2025 for:
      - ML risk-adjusted strategy
      - Momentum strategy
      - Equal-weight strategy

    Returns a dict with metrics + weekly values for each strategy.
    """
    strategies = ["ML", "MOMENTUM", "EQUAL"]

    portfolio_values_net = {s: [initial_value] for s in strategies}  # time series
    prev_weights = {s: None for s in strategies}
    total_turnover = {s: 0.0 for s in strategies}
    final_weights_dict = {s: None for s in strategies}

    for k in range(len(rebal_dates) - 1):
        t0 = rebal_dates[k]
        t1 = rebal_dates[k + 1]

        # Universe at t0
        sub_t0 = df[df["Date"] == t0].copy()
        tickers = sub_t0["Ticker"].values
        names = sub_t0["Name"].values
        n = len(sub_t0)

        # Weekly stock returns from t0 to t1 for this universe
        prices = df[df["Date"].isin([t0, t1])][["Ticker", "Date", "Closing_Price"]]
        pivot = prices.pivot(index="Ticker", columns="Date", values="Closing_Price")
        pivot = pivot.reindex(index=tickers)
        r_i = (pivot[t1] - pivot[t0]) / pivot[t0]
        r_i = r_i.values

        # Compute strategy-specific weights for the rebalance date
        w_ml, _ = risk_adjusted_momentum_weights(sub_t0)
        w_mom, _ = momentum_weights(sub_t0)
        w_eq, _ = equal_weights(sub_t0)

        weights_now = {
            "ML": w_ml,
            "MOMENTUM": w_mom,
            "EQUAL": w_eq
        }

        for s in strategies:
            w_new = weights_now[s]
            w_prev = prev_weights[s]

            if w_prev is None:
                # first week: assume equal-weight start
                w_prev = np.ones(n) / n

            turnover = float(np.sum(np.abs(w_new - w_prev)))
            total_turnover[s] += turnover

            gross_r = float(np.nansum(w_new * r_i))
            cost = cost_rate * turnover
            net_r = gross_r - cost

            Vn_prev = portfolio_values_net[s][-1]
            Vn_new = Vn_prev * (1.0 + net_r)
            portfolio_values_net[s].append(Vn_new)

            prev_weights[s] = w_new

            if k == len(rebal_dates) - 2:
                final_weights_dict[s] = pd.DataFrame({
                    "Name": names,
                    "Ticker": tickers,
                    "Weight": w_new
                })

    out = {}
    for s in strategies:
        vals = portfolio_values_net[s]
        final_net_value = vals[-1]
        net_ret = final_net_value / initial_value - 1.0
        net_profit = final_net_value - initial_value

        fw = final_weights_dict[s].sort_values("Ticker").reset_index(drop=True)
        fw["WeightPct"] = fw["Weight"] * 100.0
        fw["Capital"] = fw["Weight"] * final_net_value

        weights_out = []
        for _, row in fw.iterrows():
            weights_out.append({
                "name": row["Name"],
                "ticker": row["Ticker"],
                "weight_pct": float(round(row["WeightPct"], 4)),
                "capital": float(round(row["Capital"], 2))
            })

        risk_stats = compute_risk_stats(vals)

        out[s] = {
            "final_net_value": float(round(final_net_value, 2)),
            "net_return_pct": float(round(net_ret * 100.0, 4)),
            "net_profit": float(round(net_profit, 2)),
            "total_turnover": float(round(total_turnover[s], 4)),
            "final_weights": weights_out,
            "weekly_values": vals,
            "risk_stats": risk_stats,
        }

    return out


# -----------------------------
# ROUTES
# -----------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/init", methods=["POST"])
def api_init():
    """
    Initialize portfolio:
      - Take initial portfolio value
      - Compute ML weights at the first rebalance date
      - Return weights and capital allocation
    """
    data = request.get_json()
    initial_value = float(data.get("initial_value", 1_000_000))

    t0 = rebal_dates[0]
    sub_t0 = df[df["Date"] == t0].copy()
    w_ml, _ = risk_adjusted_momentum_weights(sub_t0)

    capital_alloc = w_ml * initial_value
    out = []
    for name, ticker, w, cap in zip(sub_t0["Name"], sub_t0["Ticker"], w_ml, capital_alloc):
        out.append({
            "name": name,
            "ticker": ticker,
            "weight_pct": float(round(w * 100.0, 4)),
            "capital": float(round(cap, 2))
        })

    return jsonify({
        "initial_date": t0.strftime("%Y-%m-%d"),
        "initial_value": initial_value,
        "weights": out
    })


@app.route("/api/simulate", methods=["POST"])
def api_simulate():
    """
    Run simulation for June 2025 based on:
      - initial portfolio value
      - transaction cost entered by user

    Return metrics for:
      - ML
      - Momentum
      - Equal-Weight
    Along with risk stats for ML & Momentum.
    """
    data = request.get_json()
    initial_value = float(data.get("initial_value", 1_000_000))
    tc_percent = float(data.get("transaction_cost", 0.1))
    cost_rate = tc_percent / 100.0

    sim_results = run_simulation(initial_value=initial_value, cost_rate=cost_rate)

    return jsonify({
        "initial_value": initial_value,
        "transaction_cost_rate": cost_rate,
        "ml": sim_results["ML"],
        "momentum": sim_results["MOMENTUM"],
        "equal": sim_results["EQUAL"],
        "ml_risk": sim_results["ML"]["risk_stats"],
        "momentum_risk": sim_results["MOMENTUM"]["risk_stats"],
    })


if __name__ == "__main__":
    app.run(debug=True)

