# Foresight — AI Stock Predictor

**Predict tomorrow, today.**

A Flask web app with secure login/signup, a live market dashboard, stock
list, watchlist, a simulated portfolio, and an AI Insights engine that
forecasts short- and long-term price trends for a fixed set of stocks.

## Stocks covered
Hindustan Unilever, HDFC Bank, ICICI Bank, State Bank of India, Tata Steel,
Tata Consultancy Services, Apple (AAPL), IRCTC, Adani Power, Axis Bank,
Indian Oil.

## 1. Setup

```bash
cd foresight
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Run

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser. The first run creates a
local SQLite database (`foresight.db`) automatically — sign up for a new
account, then log in.

## 3. How the AI prediction works

For each stock, Foresight pulls a year of daily closing prices via
`yfinance`, then:

1. Fits a linear trend on **log-prices** (`numpy.polyfit`) — this captures
   compounding growth/decline rather than a naive straight line.
2. Computes a short-term **momentum** signal from the crossover between a
   10-day and 30-day exponential moving average.
3. Projects the trend forward for the horizon you choose (2 days, 1 week,
   1 month, 2 months, 6 months, 1 year, or a custom number of days),
   nudged by the momentum term.
4. Reports a **confidence score** derived from how well the trend line
   fits the historical data (R²) and recent volatility.

This is a transparent statistical model (not a black-box neural net),
which makes it easy to explain in a demo/viva — every number it shows can
be traced back to a specific calculation in `predict_trend()` in `app.py`.

> Note: this is a simulated/educational tool. Nothing here is financial
> advice, and predictions can be wrong — markets are hard.

## 4. Project structure

```
foresight/
├── app.py                 # Flask app: routes, auth, DB, AI engine
├── requirements.txt
├── foresight.db            # created automatically on first run
├── templates/
│   ├── base.html           # shell for logged-in pages (sidebar nav)
│   ├── auth_base.html      # shell for landing / login / signup
│   ├── landing.html
│   ├── login.html
│   ├── signup.html
│   ├── dashboard.html      # market trends + AI Insights panel
│   ├── market.html         # full market overview table
│   ├── stocks.html         # stock list, add to watchlist, buy
│   ├── watchlist.html
│   └── portfolio.html      # holdings, live valuation, P&L
└── static/
    ├── css/style.css       # dark blue/black theme
    └── js/app.js           # AI chart, watchlist, buy modal, sell
```

## 5. If you want to extend it later
- Swap the regression model in `predict_trend()` for a real ML model
  (e.g. scikit-learn, Prophet, or an LSTM) — the API contract
  (`/api/predict/<ticker>`) stays the same either way.
- Add real order execution / brokerage integration for the portfolio.
- Add password reset via email, and rate-limit login attempts for extra
  security.
