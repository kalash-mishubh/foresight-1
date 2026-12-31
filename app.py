"""
FORESIGHT — AI Stock Predictor
--------------------------------
A Flask web app with secure auth, a live market dashboard, watchlist,
simulated portfolio, and an AI insights engine that predicts short and
long term price trends for a fixed universe of stocks using yfinance
historical data + a regression-based forecasting model.

Run:
    pip install -r requirements.txt
    python app.py
Then open http://127.0.0.1:5000
"""

import os
import sqlite3
import math
from datetime import datetime, timedelta

import numpy as np
import yfinance as yf
from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash
from werkzeug.security import generate_password_hash, check_password_hash

# ----------------------------------------------------------------------
# App / DB setup
# ----------------------------------------------------------------------

app = Flask(__name__)
app.secret_key = os.environ.get("FORESIGHT_SECRET_KEY", "dev-secret-change-me")

DB_PATH = os.path.join(os.path.dirname(__file__), "foresight.db")

# The fixed universe of stocks this app covers, mapped to yfinance tickers.
STOCKS = {
    "HINDUNILVR.NS": {"name": "Hindustan Unilever", "sector": "FMCG"},
    "HDFCBANK.NS":   {"name": "HDFC Bank",           "sector": "Banking"},
    "ICICIBANK.NS":  {"name": "ICICI Bank",          "sector": "Banking"},
    "SBIN.NS":       {"name": "State Bank of India", "sector": "Banking"},
    "TATASTEEL.NS":  {"name": "Tata Steel",          "sector": "Metals"},
    "TCS.NS":        {"name": "Tata Consultancy Services", "sector": "IT"},
    "AAPL":          {"name": "Apple Inc.",          "sector": "Technology"},
    "IRCTC.NS":      {"name": "IRCTC",               "sector": "Travel/Tech"},
    "ADANIPOWER.NS": {"name": "Adani Power",          "sector": "Energy"},
    "AXISBANK.NS":   {"name": "Axis Bank",           "sector": "Banking"},
    "IOC.NS":        {"name": "Indian Oil Corporation", "sector": "Energy"},
}


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS watchlist (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            ticker TEXT NOT NULL,
            added_at TEXT NOT NULL,
            UNIQUE(user_id, ticker)
        );

        CREATE TABLE IF NOT EXISTS portfolio (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            ticker TEXT NOT NULL,
            quantity REAL NOT NULL,
            buy_price REAL NOT NULL,
            bought_at TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()


# ----------------------------------------------------------------------
# Auth helpers
# ----------------------------------------------------------------------

def current_user():
    if "user_id" not in session:
        return None
    conn = get_db()
    user = conn.execute("SELECT * FROM users WHERE id = ?", (session["user_id"],)).fetchone()
    conn.close()
    return user


def login_required(view):
    from functools import wraps

    @wraps(view)
    def wrapped(*args, **kwargs):
        if not current_user():
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)

    return wrapped


# ----------------------------------------------------------------------
# Market data helpers (yfinance)
# ----------------------------------------------------------------------

_cache = {}
_CACHE_TTL = timedelta(minutes=5)


def get_history(ticker, period="1y", interval="1d"):
    """Cached fetch of historical OHLC data for a ticker."""
    key = (ticker, period, interval)
    now = datetime.utcnow()
    if key in _cache and now - _cache[key][0] < _CACHE_TTL:
        return _cache[key][1]

    try:
        data = yf.Ticker(ticker).history(period=period, interval=interval)
        data = data.dropna()
    except Exception:
        data = None

    _cache[key] = (now, data)
    return data


def get_quote(ticker):
    """Latest price + daily change for a ticker, with graceful fallback."""
    hist = get_history(ticker, period="5d", interval="1d")
    if hist is None or hist.empty:
        return {"price": None, "change": None, "change_pct": None, "prev_close": None}

    last_close = float(hist["Close"].iloc[-1])
    prev_close = float(hist["Close"].iloc[-2]) if len(hist) > 1 else last_close
    change = last_close - prev_close
    change_pct = (change / prev_close * 100) if prev_close else 0.0
    return {
        "price": round(last_close, 2),
        "change": round(change, 2),
        "change_pct": round(change_pct, 2),
        "prev_close": round(prev_close, 2),
    }


# ----------------------------------------------------------------------
# AI prediction engine
# ----------------------------------------------------------------------
# Approach: pull daily closes over a lookback window, fit trend + momentum
# using weighted linear regression (numpy polyfit) on log-prices, blend
# with a short exponential-moving-average momentum term, then project
# forward for the requested horizon. A confidence score is derived from
# the R^2 fit quality and recent volatility. This is a transparent,
# explainable statistical model — not a black box — which is exactly
# what you want to be able to describe in a viva/demo.

def predict_trend(ticker, horizon_days):
    hist = get_history(ticker, period="1y", interval="1d")
    if hist is None or hist.empty or len(hist) < 20:
        return None

    closes = hist["Close"].values.astype(float)
    n = len(closes)
    log_prices = np.log(closes)
    x = np.arange(n)

    # Fit a linear trend on log-prices (captures compounding growth/decline)
    slope, intercept = np.polyfit(x, log_prices, 1)
    fitted = slope * x + intercept
    residuals = log_prices - fitted
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((log_prices - np.mean(log_prices)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

    # Short-term momentum: EMA(10) vs EMA(30) crossover strength
    def ema(vals, span):
        alpha = 2 / (span + 1)
        e = [vals[0]]
        for v in vals[1:]:
            e.append(alpha * v + (1 - alpha) * e[-1])
        return np.array(e)

    ema_fast = ema(closes, 10)
    ema_slow = ema(closes, 30)
    momentum = (ema_fast[-1] - ema_slow[-1]) / ema_slow[-1]

    # Volatility (annualized-ish daily std of returns)
    returns = np.diff(log_prices)
    volatility = float(np.std(returns[-60:])) if len(returns) >= 5 else float(np.std(returns))

    # Project forward: blend trend slope with a decayed momentum kick
    last_log_price = log_prices[-1]
    momentum_kick = np.clip(momentum, -0.05, 0.05)
    projected_log = last_log_price + slope * horizon_days + momentum_kick * min(horizon_days / 10, 1)
    predicted_price = float(np.exp(projected_log))
    current_price = float(closes[-1])

    change_pct = (predicted_price - current_price) / current_price * 100
    direction = "bullish" if change_pct > 0.5 else ("bearish" if change_pct < -0.5 else "neutral")

    # Confidence: strong fit + low volatility => higher confidence
    confidence = np.clip((r_squared * 0.7) + ((1 - min(volatility * 20, 1)) * 0.3), 0.05, 0.97)

    # Simple projected path for charting (day by day between now and horizon)
    days_out = list(range(0, horizon_days + 1))
    path = []
    for d in days_out:
        p = float(np.exp(last_log_price + slope * d + momentum_kick * min(d / 10, 1)))
        path.append(round(p, 2))

    return {
        "ticker": ticker,
        "current_price": round(current_price, 2),
        "predicted_price": round(predicted_price, 2),
        "change_pct": round(change_pct, 2),
        "direction": direction,
        "confidence": round(float(confidence) * 100, 1),
        "r_squared": round(float(r_squared), 3),
        "volatility": round(float(volatility) * 100, 2),
        "horizon_days": horizon_days,
        "path": path,
    }


# ----------------------------------------------------------------------
# Routes — pages
# ----------------------------------------------------------------------

@app.route("/")
def landing():
    if current_user():
        return redirect(url_for("dashboard"))
    return render_template("landing.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm", "")

        if not name or not email or not password:
            flash("Please fill in every field.", "error")
            return render_template("signup.html")
        if len(password) < 8:
            flash("Password must be at least 8 characters.", "error")
            return render_template("signup.html")
        if password != confirm:
            flash("Passwords don't match.", "error")
            return render_template("signup.html")

        conn = get_db()
        existing = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if existing:
            conn.close()
            flash("An account with that email already exists.", "error")
            return render_template("signup.html")

        conn.execute(
            "INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (name, email, generate_password_hash(password), datetime.utcnow().isoformat()),
        )
        conn.commit()
        user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        conn.close()

        session["user_id"] = user["id"]
        return redirect(url_for("dashboard"))

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        conn = get_db()
        user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        conn.close()

        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            next_url = request.args.get("next") or url_for("dashboard")
            return redirect(next_url)

        flash("Invalid email or password.", "error")
        return render_template("login.html")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("landing"))


@app.route("/dashboard")
@login_required
def dashboard():
    user = current_user()
    quotes = {t: get_quote(t) for t in STOCKS}
    return render_template("dashboard.html", user=user, stocks=STOCKS, quotes=quotes)


@app.route("/market")
@login_required
def market():
    user = current_user()
    quotes = {t: get_quote(t) for t in STOCKS}
    return render_template("market.html", user=user, stocks=STOCKS, quotes=quotes)


@app.route("/stocks")
@login_required
def stocks_page():
    user = current_user()
    conn = get_db()
    watch_rows = conn.execute("SELECT ticker FROM watchlist WHERE user_id = ?", (user["id"],)).fetchall()
    conn.close()
    watched = {r["ticker"] for r in watch_rows}
    quotes = {t: get_quote(t) for t in STOCKS}
    return render_template("stocks.html", user=user, stocks=STOCKS, quotes=quotes, watched=watched)


@app.route("/watchlist")
@login_required
def watchlist_page():
    user = current_user()
    conn = get_db()
    rows = conn.execute("SELECT ticker FROM watchlist WHERE user_id = ?", (user["id"],)).fetchall()
    conn.close()
    tickers = [r["ticker"] for r in rows]
    quotes = {t: get_quote(t) for t in tickers}
    return render_template("watchlist.html", user=user, stocks=STOCKS, tickers=tickers, quotes=quotes)


@app.route("/portfolio")
@login_required
def portfolio_page():
    user = current_user()
    conn = get_db()
    rows = conn.execute("SELECT * FROM portfolio WHERE user_id = ? ORDER BY bought_at DESC", (user["id"],)).fetchall()
    conn.close()

    holdings = []
    total_value = 0.0
    total_invested = 0.0
    for r in rows:
        q = get_quote(r["ticker"])
        price = q["price"] or r["buy_price"]
        value = price * r["quantity"]
        invested = r["buy_price"] * r["quantity"]
        total_value += value
        total_invested += invested
        holdings.append({
            "id": r["id"],
            "ticker": r["ticker"],
            "name": STOCKS.get(r["ticker"], {}).get("name", r["ticker"]),
            "quantity": r["quantity"],
            "buy_price": r["buy_price"],
            "current_price": price,
            "value": round(value, 2),
            "pnl": round(value - invested, 2),
            "pnl_pct": round((value - invested) / invested * 100, 2) if invested else 0,
        })

    return render_template(
        "portfolio.html",
        user=user,
        stocks=STOCKS,
        holdings=holdings,
        total_value=round(total_value, 2),
        total_invested=round(total_invested, 2),
        total_pnl=round(total_value - total_invested, 2),
    )


# ----------------------------------------------------------------------
# Routes — JSON APIs (used by dashboard JS for charts / actions)
# ----------------------------------------------------------------------

@app.route("/api/history/<ticker>")
@login_required
def api_history(ticker):
    if ticker not in STOCKS:
        return jsonify({"error": "unknown ticker"}), 404
    period = request.args.get("period", "6mo")
    hist = get_history(ticker, period=period, interval="1d")
    if hist is None or hist.empty:
        return jsonify({"error": "no data available"}), 502
    labels = [d.strftime("%Y-%m-%d") for d in hist.index]
    closes = [round(float(c), 2) for c in hist["Close"].values]
    return jsonify({"labels": labels, "closes": closes})


@app.route("/api/predict/<ticker>")
@login_required
def api_predict(ticker):
    if ticker not in STOCKS:
        return jsonify({"error": "unknown ticker"}), 404
    horizon = request.args.get("horizon", "2d")
    mapping = {"2d": 2, "1w": 7, "1m": 30, "2m": 60, "6m": 182, "1y": 365}
    horizon_days = mapping.get(horizon)
    if horizon_days is None:
        try:
            horizon_days = max(1, min(365, int(horizon)))
        except ValueError:
            horizon_days = 2

    result = predict_trend(ticker, horizon_days)
    if result is None:
        return jsonify({"error": "not enough data to predict"}), 502
    result["name"] = STOCKS[ticker]["name"]
    return jsonify(result)


@app.route("/api/watchlist/toggle", methods=["POST"])
@login_required
def api_watchlist_toggle():
    user = current_user()
    ticker = request.json.get("ticker")
    if ticker not in STOCKS:
        return jsonify({"error": "unknown ticker"}), 404

    conn = get_db()
    existing = conn.execute(
        "SELECT id FROM watchlist WHERE user_id = ? AND ticker = ?", (user["id"], ticker)
    ).fetchone()
    if existing:
        conn.execute("DELETE FROM watchlist WHERE id = ?", (existing["id"],))
        conn.commit()
        conn.close()
        return jsonify({"status": "removed"})
    else:
        conn.execute(
            "INSERT INTO watchlist (user_id, ticker, added_at) VALUES (?, ?, ?)",
            (user["id"], ticker, datetime.utcnow().isoformat()),
        )
        conn.commit()
        conn.close()
        return jsonify({"status": "added"})


@app.route("/api/portfolio/buy", methods=["POST"])
@login_required
def api_portfolio_buy():
    user = current_user()
    data = request.json or {}
    ticker = data.get("ticker")
    try:
        quantity = float(data.get("quantity", 0))
    except (TypeError, ValueError):
        quantity = 0

    if ticker not in STOCKS or quantity <= 0:
        return jsonify({"error": "invalid order"}), 400

    quote = get_quote(ticker)
    if not quote["price"]:
        return jsonify({"error": "price unavailable, try again"}), 502

    conn = get_db()
    conn.execute(
        "INSERT INTO portfolio (user_id, ticker, quantity, buy_price, bought_at) VALUES (?, ?, ?, ?, ?)",
        (user["id"], ticker, quantity, quote["price"], datetime.utcnow().isoformat()),
    )
    conn.commit()
    conn.close()
    return jsonify({"status": "bought", "price": quote["price"]})


@app.route("/api/portfolio/sell/<int:holding_id>", methods=["POST"])
@login_required
def api_portfolio_sell(holding_id):
    user = current_user()
    conn = get_db()
    conn.execute("DELETE FROM portfolio WHERE id = ? AND user_id = ?", (holding_id, user["id"]))
    conn.commit()
    conn.close()
    return jsonify({"status": "sold"})


if __name__ == "__main__":
    init_db()
    app.run(debug=True, port=5000)
