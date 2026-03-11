"""Score a submission.csv against market data.

Usage:
    python score.py
    python score.py --data data/test.csv --trades data/submission.csv
"""
import argparse, json, sys
import numpy as np
import pandas as pd

MINUTES_PER_YEAR = 365 * 24 * 60
ANNUALIZATION = np.sqrt(MINUTES_PER_YEAR)
EPSILON = 1e-9


def main():
    p = argparse.ArgumentParser(description="Score a submission")
    p.add_argument("--data", default="data/test.csv", help="Merged market data CSV")
    p.add_argument("--trades", default="data/submission.csv", help="Submission CSV")
    p.add_argument("--fiat", type=float, default=500_000.0)
    p.add_argument("--token1", type=float, default=100.0)
    p.add_argument("--token2", type=float, default=10.0)
    p.add_argument("--fee_bps", type=float, default=3.0, help="Fee in basis points")
    args = p.parse_args()

    fee = args.fee_bps / 10_000

    # ── Load data ──
    market = pd.read_csv(args.data)
    trades = pd.read_csv(args.trades)
    market.sort_values("timestamp", inplace=True)

    # ── Balances ──
    bal = {"fiat": args.fiat, "token_1": args.token1, "token_2": args.token2}
    initial_bal = bal.copy()

    # ── Build price series per pair ──
    prices = {"token_1/fiat": None, "token_2/fiat": None, "token_1/token_2": None}
    first_prices = {}
    equity_history = []

    # Index trades by timestamp for fast lookup
    trade_map = {}
    for _, t in trades.iterrows():
        ts = t["timestamp"]
        trade_map.setdefault(ts, []).append(t)

    turnover = 0.0
    total_fees = 0.0
    trade_count = 0

    def portfolio_value():
        v = bal["fiat"]
        if prices["token_1/fiat"] is not None:
            v += bal["token_1"] * prices["token_1/fiat"]
        if prices["token_2/fiat"] is not None:
            v += bal["token_2"] * prices["token_2/fiat"]
        elif prices["token_1/fiat"] is not None and prices["token_1/token_2"] is not None:
            v += (bal["token_2"] / prices["token_1/token_2"]) * prices["token_1/fiat"]
        return v

    # ── Replay ──
    for ts, group in market.groupby("timestamp"):
        for _, row in group.iterrows():
            pair = row["symbol"]
            prices[pair] = row["close"]
            if pair not in first_prices:
                first_prices[pair] = row["close"]

        equity_history.append(portfolio_value())

        # Execute trades at this timestamp
        if ts in trade_map:
            for t in trade_map[ts]:
                pair = t["pair"]
                side = t["side"]
                qty = float(t["qty"])
                base, quote = pair.split("/")
                price = prices.get(pair)
                if price is None:
                    continue

                if side == "buy":
                    cost = qty * price
                    fee_amt = cost * fee
                    total = cost + fee_amt
                    if bal[quote] >= total:
                        bal[quote] -= total
                        bal[base] += qty
                        turnover += total
                        total_fees += fee_amt
                        trade_count += 1

                elif side == "sell":
                    if bal[base] >= qty:
                        proceeds = qty * price
                        fee_amt = proceeds * fee
                        bal[quote] += proceeds - fee_amt
                        bal[base] -= qty
                        turnover += proceeds
                        total_fees += fee_amt
                        trade_count += 1

    # ── Metrics ──
    eq = np.array(equity_history, dtype=np.float64)
    rets = np.diff(eq) / (eq[:-1] + EPSILON)

    sharpe = ANNUALIZATION * rets.mean() / (rets.std(ddof=1) + EPSILON)

    cummax = np.maximum.accumulate(eq)
    max_dd = ((eq - cummax) / cummax).min()

    sharpe_c = 0.7 * sharpe
    dd_c = 0.2 * abs(max_dd)
    tv_c = 0.1 * (turnover / 1e6)
    score = sharpe_c - dd_c - tv_c

    # HODL value
    hodl = initial_bal["fiat"]
    if prices["token_1/fiat"]:
        hodl += initial_bal["token_1"] * prices["token_1/fiat"]
    if prices["token_2/fiat"]:
        hodl += initial_bal["token_2"] * prices["token_2/fiat"]

    result = {
        "score": round(score, 4),
        "pnl": {
            "absolute": round(eq[-1] - eq[0], 4),
            "percentage": round((eq[-1] - eq[0]) / eq[0] * 100, 4),
            "initial_equity": round(eq[0], 4),
            "final_equity": round(eq[-1], 4),
        },
        "balances": {
            "initial": {k: round(v, 4) for k, v in initial_bal.items()},
            "final": {k: round(v, 4) for k, v in bal.items()},
        },
        "prices": {
            "initial": {k: v for k, v in first_prices.items()},
            "final": {k: v for k, v in prices.items()},
        },
        "trading": {
            "sharpe": round(sharpe, 4),
            "max_drawdown": round(max_dd, 6),
            "turnover": round(turnover, 4),
            "trade_count": trade_count,
            "total_fees_paid": round(total_fees, 4),
        },
        "hodl": {
            "value": round(hodl, 4),
            "pnl_pct": round((hodl - eq[0]) / eq[0] * 100, 4),
        },
        "score_components": {
            "sharpe_contribution": round(sharpe_c, 4),
            "drawdown_penalty": round(dd_c, 4),
            "turnover_penalty": round(tv_c, 4),
        },
    }

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
