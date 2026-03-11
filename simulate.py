"""
Comprehensive strategy simulator.
Generates bull/bear/sideways/volatile/crash-recovery scenarios,
tests multiple strategy approaches, finds the one that maximizes
score = 0.7*Sharpe - 0.2*|MaxDD| - 0.1*(turnover/1e6)
across ALL scenarios.
"""
import math
import random
import numpy as np
from collections import deque
from itertools import product

MINUTES_PER_YEAR = 365 * 24 * 60
ANNUALIZATION_FACTOR = math.sqrt(MINUTES_PER_YEAR)
EPSILON = 1e-9
FEE = 0.0003
N_MINUTES = 86400  # ~60 days
RESAMPLE = 60      # resample to hourly bars for speed
N_BARS = N_MINUTES // RESAMPLE

# ---------- scoring ----------
BARS_PER_YEAR = MINUTES_PER_YEAR / RESAMPLE
ANN_FACTOR = math.sqrt(BARS_PER_YEAR)

def sharpe(rets):
    return ANN_FACTOR * rets.mean() / (rets.std(ddof=1) + EPSILON)

def max_drawdown(eq):
    cm = np.maximum.accumulate(eq)
    return ((eq - cm) / cm).min()

def score_fn(sh, mdd, turnover):
    return 0.7 * sh - 0.2 * abs(mdd) - 0.1 * (turnover / 1e6)

# ---------- synthetic data generators ----------
def generate_gbm(n, mu_annual, sigma_annual, p0):
    dt = RESAMPLE / MINUTES_PER_YEAR
    mu_dt = (mu_annual - 0.5 * sigma_annual**2) * dt
    sig_dt = sigma_annual * math.sqrt(dt)
    log_returns = np.random.normal(mu_dt, sig_dt, n)
    prices = p0 * np.exp(np.cumsum(log_returns))
    return prices

def make_scenario(name, seed=0):
    """Return dict of {pair: close_array} for a scenario."""
    np.random.seed(hash(f"{name}_{seed}") % 2**31)

    scenarios = {
        # Bull markets
        "strong_bull":    (1.20, 0.60, 1.50, 0.80),   # BTC +120%/yr, ETH +150%/yr
        "mild_bull":      (0.40, 0.50, 0.50, 0.65),   # moderate up
        "btc_bull_eth_flat": (0.80, 0.55, 0.05, 0.70),
        # Bear markets
        "strong_bear":    (-0.60, 0.70, -0.70, 0.85),  # heavy decline
        "mild_bear":      (-0.20, 0.50, -0.25, 0.65),
        "btc_flat_eth_bear": (0.05, 0.45, -0.50, 0.80),
        # Sideways
        "sideways_low_vol": (0.02, 0.25, 0.03, 0.30),
        "sideways_high_vol":(0.0, 0.80, 0.0, 0.95),
        # Crash + recovery
        "crash_recovery":  (-0.10, 0.90, -0.15, 1.00),  # V-shape
        "slow_bleed":      (-0.35, 0.35, -0.40, 0.45),
        # Pump and dump
        "pump_dump":       (0.10, 1.20, 0.15, 1.40),
    }
    mu_btc, sig_btc, mu_eth, sig_eth = scenarios.get(name, (0.1, 0.5, 0.1, 0.7))

    btc = generate_gbm(N_BARS, mu_btc, sig_btc, 84000)
    eth = generate_gbm(N_BARS, mu_eth, sig_eth, 2300)
    cross = eth / btc

    # For crash_recovery: inject a 30% crash then recovery
    if name == "crash_recovery":
        mid = N_BARS // 3
        crash_len = N_BARS // 6
        for i in range(crash_len):
            factor = 1 - 0.30 * (i / crash_len)
            btc[mid + i] *= factor
            eth[mid + i] *= factor * 0.9
        for i in range(crash_len, crash_len * 3):
            if mid + i < N_BARS:
                recovery = min(1.0, 0.70 + 0.30 * ((i - crash_len) / (crash_len * 2)))
                btc[mid + i] *= recovery
                eth[mid + i] *= recovery * 0.95
        cross = eth / btc

    if name == "pump_dump":
        mid = N_BARS // 2
        pump_len = N_BARS // 8
        for i in range(pump_len):
            factor = 1 + 0.50 * (i / pump_len)
            btc[mid + i] *= factor
            eth[mid + i] *= factor
        for i in range(pump_len, pump_len * 2):
            if mid + i < N_BARS:
                factor = 1.50 - 0.60 * ((i - pump_len) / pump_len)
                btc[mid + i] *= factor
                eth[mid + i] *= factor
        cross = eth / btc

    return {"btc": btc, "eth": eth, "cross": cross}

# Also load real data if available
def load_real_data():
    try:
        import pandas as pd
        df = pd.read_csv("data/test.csv")
        df = df.sort_values("timestamp")
        btc_prices = df[df["symbol"] == "token_2/fiat"]["close"].values
        eth_prices = df[df["symbol"] == "token_1/fiat"]["close"].values
        cross_prices = df[df["symbol"] == "token_1/token_2"]["close"].values
        n = min(len(btc_prices), len(eth_prices), len(cross_prices))
        # Resample to hourly
        btc_prices = btc_prices[:n][::RESAMPLE]
        eth_prices = eth_prices[:n][::RESAMPLE]
        cross_prices = cross_prices[:n][::RESAMPLE]
        return {"btc": btc_prices, "eth": eth_prices, "cross": cross_prices}
    except Exception:
        return None

# ---------- strategy implementations ----------

class TrendFollowSMA:
    """Trend-following with SMA. Sell to fiat when below SMA, buy back above."""
    def __init__(self, sma_len, hysteresis, dd_stop):
        self.sma_len = sma_len
        self.hyst = hysteresis
        self.dd_stop = dd_stop
        self.prices_btc = deque(maxlen=sma_len + 10)
        self.sma_sum = 0.0
        self.sma_count = 0
        self.in_crypto = True
        self.swapped_eth = False
        self.stopped = False
        self.equity_peak = None
        self.step = 0
        self.last_trade_step = -9999
        self.cooldown = 1440 // RESAMPLE  # 1 day min between trades

    def on_data(self, p1, p2, cx, bal):
        self.step += 1

        # Incremental SMA
        if self.sma_count >= self.sma_len:
            self.sma_sum -= self.prices_btc[-self.sma_len]
        self.prices_btc.append(p2)
        self.sma_sum += p2
        self.sma_count = min(self.sma_count + 1, self.sma_len)

        eq = bal["fiat"] + bal["token_1"] * p1 + bal["token_2"] * p2
        self.equity_peak = max(self.equity_peak or eq, eq)

        orders = []

        if self.stopped:
            return orders

        # Swap ETH to BTC via cross (near zero turnover cost)
        if not self.swapped_eth and cx > 0 and bal["token_1"] > 1e-10:
            self.swapped_eth = True
            orders.append(("cross_sell", bal["token_1"]))
            return orders

        # Hard stop
        dd = (eq - self.equity_peak) / self.equity_peak
        if dd < -self.dd_stop and self.in_crypto:
            self.stopped = True
            self.in_crypto = False
            if bal["token_2"] > 1e-10:
                orders.append(("sell_btc", bal["token_2"]))
            if bal["token_1"] > 1e-10:
                orders.append(("sell_eth", bal["token_1"]))
            return orders

        if self.sma_count < self.sma_len:
            return orders

        sma = self.sma_sum / self.sma_count
        cool_ok = (self.step - self.last_trade_step) >= self.cooldown

        if self.in_crypto and p2 < sma * (1 - self.hyst) and cool_ok:
            self.in_crypto = False
            self.last_trade_step = self.step
            if bal["token_2"] > 1e-10:
                orders.append(("sell_btc", bal["token_2"]))
        elif not self.in_crypto and not self.stopped and p2 > sma * (1 + self.hyst) and cool_ok:
            self.in_crypto = True
            self.last_trade_step = self.step
            self.equity_peak = eq  # reset peak
            if bal["fiat"] > 100:
                qty = (bal["fiat"] * 0.99) / (p2 * (1 + FEE))
                orders.append(("buy_btc", qty))

        return orders


class PureHold:
    """Do absolutely nothing."""
    def __init__(self):
        pass
    def on_data(self, p1, p2, cx, bal):
        return []


class SwapAndHold:
    """Swap ETH to BTC, buy BTC with fiat, hold."""
    def __init__(self):
        self.swapped = False
        self.bought = False
    def on_data(self, p1, p2, cx, bal):
        orders = []
        if not self.swapped and cx > 0 and bal["token_1"] > 1e-10:
            self.swapped = True
            orders.append(("cross_sell", bal["token_1"]))
            return orders
        if not self.bought and bal["fiat"] > 100 and p2 > 0:
            self.bought = True
            qty = (bal["fiat"] * 0.99) / (p2 * (1 + FEE))
            orders.append(("buy_btc", qty))
        return orders


class SwapHoldStopLoss:
    """Swap+hold but sell everything if portfolio drops X%."""
    def __init__(self, dd_stop):
        self.dd_stop = dd_stop
        self.swapped = False
        self.bought = False
        self.stopped = False
        self.equity_peak = None

    def on_data(self, p1, p2, cx, bal):
        eq = bal["fiat"] + bal["token_1"] * p1 + bal["token_2"] * p2
        self.equity_peak = max(self.equity_peak or eq, eq)
        orders = []

        if self.stopped:
            return orders

        if not self.swapped and cx > 0 and bal["token_1"] > 1e-10:
            self.swapped = True
            orders.append(("cross_sell", bal["token_1"]))
            return orders
        if not self.bought and bal["fiat"] > 100 and p2 > 0:
            self.bought = True
            qty = (bal["fiat"] * 0.99) / (p2 * (1 + FEE))
            orders.append(("buy_btc", qty))
            return orders

        dd = (eq - self.equity_peak) / self.equity_peak
        if dd < -self.dd_stop and bal["token_2"] > 1e-10:
            self.stopped = True
            orders.append(("sell_btc", bal["token_2"]))
        return orders


class TrendOnce:
    """Wait N bars, then make ONE decision: go all-in BTC or sell all to fiat."""
    def __init__(self, wait_bars, sell_if_down=True):
        self.wait = wait_bars
        self.sell_if_down = sell_if_down
        self.step = 0
        self.first_btc = None
        self.decided = False
        self.action = None
        self.swapped_eth = False
        self.done_action = False

    def on_data(self, p1, p2, cx, bal):
        self.step += 1
        if self.first_btc is None:
            self.first_btc = p2
        orders = []

        if self.done_action:
            return orders

        if not self.decided and self.step >= self.wait:
            self.decided = True
            change = (p2 - self.first_btc) / self.first_btc
            if change >= 0:
                self.action = "buy"
            elif self.sell_if_down:
                self.action = "sell"
            else:
                self.action = None
                self.done_action = True

        if self.action == "buy":
            if not self.swapped_eth and cx > 0 and bal["token_1"] > 1e-10:
                self.swapped_eth = True
                orders.append(("cross_sell", bal["token_1"]))
                return orders
            if bal["fiat"] > 100 and p2 > 0:
                qty = (bal["fiat"] * 0.99) / (p2 * (1 + FEE))
                orders.append(("buy_btc", qty))
                self.done_action = True
        elif self.action == "sell":
            if bal["token_2"] > 1e-10:
                orders.append(("sell_btc", bal["token_2"]))
            if bal["token_1"] > 1e-10:
                orders.append(("sell_eth", bal["token_1"]))
            self.done_action = True

        return orders


class AdaptiveTrend:
    """Wait, then: buy if not too bearish, sell if very bearish, hold if mildly bearish."""
    def __init__(self, wait_bars, sell_threshold):
        self.wait = wait_bars
        self.sell_thr = sell_threshold
        self.step = 0
        self.first_btc = None
        self.decided = False
        self.action = None
        self.swapped_eth = False
        self.done = False

    def on_data(self, p1, p2, cx, bal):
        self.step += 1
        if self.first_btc is None:
            self.first_btc = p2
        if self.done:
            return []

        if not self.decided and self.step >= self.wait:
            self.decided = True
            mom = (p2 - self.first_btc) / self.first_btc
            if mom >= self.sell_thr:
                self.action = "buy"
            else:
                self.action = "sell"

        if not self.decided:
            return []

        orders = []
        if self.action == "buy":
            if not self.swapped_eth and cx > 0 and bal["token_1"] > 1e-10:
                self.swapped_eth = True
                orders.append(("cross_sell", bal["token_1"]))
                return orders
            if bal["fiat"] > 100 and p2 > 0:
                qty = (bal["fiat"] * 0.99) / (p2 * (1 + FEE))
                orders.append(("buy_btc", qty))
                self.done = True
        elif self.action == "sell":
            if bal["token_2"] > 1e-10:
                orders.append(("sell_btc", bal["token_2"]))
            if bal["token_1"] > 1e-10:
                orders.append(("sell_eth", bal["token_1"]))
            self.done = True

        return orders


class PartialSwapHold:
    """Swap ETH->BTC, buy BTC with fraction of fiat."""
    def __init__(self, fiat_pct):
        self.fiat_pct = fiat_pct
        self.swapped = False
        self.bought = False

    def on_data(self, p1, p2, cx, bal):
        orders = []
        if not self.swapped and cx > 0 and bal["token_1"] > 1e-10:
            self.swapped = True
            orders.append(("cross_sell", bal["token_1"]))
            return orders
        if not self.bought and bal["fiat"] > 100 and p2 > 0:
            self.bought = True
            spend = bal["fiat"] * self.fiat_pct * 0.99
            qty = spend / (p2 * (1 + FEE))
            orders.append(("buy_btc", qty))
        return orders


class MomentumSwitch:
    """Switch between crypto and fiat based on momentum."""
    def __init__(self, lookback, threshold, dd_stop):
        self.lookback = lookback
        self.threshold = threshold
        self.dd_stop = dd_stop
        self.btc_hist = deque(maxlen=lookback + 10)
        self.swapped_eth = False
        self.in_crypto = True
        self.stopped = False
        self.equity_peak = None
        self.step = 0
        self.last_trade = -9999

    def on_data(self, p1, p2, cx, bal):
        self.step += 1
        self.btc_hist.append(p2)
        eq = bal["fiat"] + bal["token_1"] * p1 + bal["token_2"] * p2
        self.equity_peak = max(self.equity_peak or eq, eq)
        orders = []

        if self.stopped:
            return orders

        if not self.swapped_eth and cx > 0 and bal["token_1"] > 1e-10:
            self.swapped_eth = True
            orders.append(("cross_sell", bal["token_1"]))
            return orders

        dd = (eq - self.equity_peak) / self.equity_peak
        if dd < -self.dd_stop and self.in_crypto:
            self.stopped = True
            self.in_crypto = False
            if bal["token_2"] > 1e-10:
                orders.append(("sell_btc", bal["token_2"]))
            return orders

        if len(self.btc_hist) <= self.lookback:
            return orders

        past = self.btc_hist[-self.lookback]
        if past <= 0:
            return orders
        mom = (p2 / past) - 1
        cool = (self.step - self.last_trade) >= (1440 // RESAMPLE)

        if self.in_crypto and mom < -self.threshold and cool:
            self.in_crypto = False
            self.last_trade = self.step
            if bal["token_2"] > 1e-10:
                orders.append(("sell_btc", bal["token_2"]))
        elif not self.in_crypto and not self.stopped and mom > self.threshold * 0.5 and cool:
            self.in_crypto = True
            self.last_trade = self.step
            self.equity_peak = eq
            if bal["fiat"] > 100:
                qty = (bal["fiat"] * 0.99) / (p2 * (1 + FEE))
                orders.append(("buy_btc", qty))

        return orders


# ---------- simulation engine ----------
def run_sim(strategy, scenario):
    btc = scenario["btc"]
    eth = scenario["eth"]
    cross = scenario["cross"]
    n = len(btc)

    bal = {"fiat": 500000.0, "token_1": 100.0, "token_2": 10.0}
    equity_hist = []
    turnover = 0.0

    for i in range(n):
        p1, p2, cx = float(eth[i]), float(btc[i]), float(cross[i])
        eq = bal["fiat"] + bal["token_1"] * p1 + bal["token_2"] * p2
        equity_hist.append(eq)

        orders = strategy.on_data(p1, p2, cx, bal)
        for order_type, qty in orders:
            if order_type == "cross_sell" and bal["token_1"] >= qty:
                proceeds = qty * cx
                fee_amt = proceeds * FEE
                bal["token_2"] += proceeds - fee_amt
                bal["token_1"] -= qty
                turnover += proceeds  # in BTC units → negligible
            elif order_type == "sell_btc" and bal["token_2"] >= qty:
                proceeds = qty * p2
                fee_amt = proceeds * FEE
                bal["fiat"] += proceeds - fee_amt
                bal["token_2"] -= qty
                turnover += proceeds
            elif order_type == "sell_eth" and bal["token_1"] >= qty:
                proceeds = qty * p1
                fee_amt = proceeds * FEE
                bal["fiat"] += proceeds - fee_amt
                bal["token_1"] -= qty
                turnover += proceeds
            elif order_type == "buy_btc" and p2 > 0:
                cost = qty * p2 * (1 + FEE)
                if bal["fiat"] >= cost:
                    bal["fiat"] -= cost
                    bal["token_2"] += qty
                    turnover += cost

    equity = np.array(equity_hist)
    if len(equity) < 2:
        return -999, 0, 0, 0
    rets = np.diff(equity) / equity[:-1]
    sh = sharpe(rets)
    mdd = max_drawdown(equity)
    sc = score_fn(sh, mdd, turnover)
    return sc, sh, mdd, turnover


# ---------- main sweep ----------
def main():
    scenario_names = [
        "strong_bull", "mild_bull", "btc_bull_eth_flat",
        "strong_bear", "mild_bear", "btc_flat_eth_bear",
        "sideways_low_vol", "sideways_high_vol",
        "crash_recovery", "slow_bleed", "pump_dump",
    ]

    # Generate scenarios (1 seed per type for speed)
    all_scenarios = {}
    for name in scenario_names:
        all_scenarios[name] = make_scenario(name, seed=0)

    real = load_real_data()
    if real is not None:
        all_scenarios["REAL_DATA"] = real
        print(f"Loaded real data: {len(real['btc'])} points")

    n_scenarios = len(all_scenarios)
    print(f"Testing across {n_scenarios} scenarios\n")

    # Define strategy grid
    strategies = {}

    # Pure hold
    strategies["hold"] = lambda: PureHold()

    # Swap+hold
    strategies["swap_hold"] = lambda: SwapAndHold()

    # SwapHold + stop-loss
    for dd in [0.08, 0.10, 0.12, 0.15, 0.20, 0.25]:
        key = f"swaphold_sl{dd}"
        strategies[key] = lambda d=dd: SwapHoldStopLoss(d)

    # TrendOnce: wait then decide
    for wait in [24, 48, 72, 120, 168]:  # 1d, 2d, 3d, 5d, 7d
        strategies[f"trend1_{wait}_sell"] = lambda w=wait: TrendOnce(w, sell_if_down=True)
        strategies[f"trend1_{wait}_hold"] = lambda w=wait: TrendOnce(w, sell_if_down=False)

    # AdaptiveTrend: buy unless very bearish, then sell
    for wait in [24, 48, 72, 120]:
        for thr in [-0.03, -0.05, -0.07, -0.10]:
            key = f"adapt_{wait}_t{thr}"
            strategies[key] = lambda w=wait, t=thr: AdaptiveTrend(w, t)

    # PartialSwapHold: varying fiat allocation
    for pct in [0.25, 0.50, 0.75, 1.0]:
        strategies[f"partial_{pct}"] = lambda p=pct: PartialSwapHold(p)

    # Trend SMA variants (values are in bars = hours)
    for sma in [72, 120, 168, 240, 336]:  # 3d, 5d, 7d, 10d, 14d
        for hyst in [0.01, 0.02, 0.03]:
            for dd in [0.15, 0.20, 0.30]:
                key = f"sma_{sma}_h{hyst}_dd{dd}"
                strategies[key] = lambda s=sma, h=hyst, d=dd: TrendFollowSMA(s, h, d)

    # Momentum variants (lookback in bars = hours)
    for lb in [48, 72, 120, 168]:  # 2d, 3d, 5d, 7d
        for thr in [0.04, 0.06, 0.08, 0.10]:
            for dd in [0.15, 0.20, 0.30]:
                key = f"mom_{lb}_t{thr}_dd{dd}"
                strategies[key] = lambda l=lb, t=thr, d=dd: MomentumSwitch(l, t, d)

    print(f"Testing {len(strategies)} strategy variants...\n")

    # Run all combos
    results = {}
    for sname, sfactory in strategies.items():
        scores = []
        for scname, scenario in all_scenarios.items():
            strat = sfactory()
            sc, sh, mdd, to = run_sim(strat, scenario)
            scores.append((scname, sc, sh, mdd, to))
        avg_score = np.mean([s[1] for s in scores])
        min_score = min(s[1] for s in scores)
        median_score = np.median([s[1] for s in scores])
        real_score = None
        for scname, sc, sh, mdd, to in scores:
            if scname == "REAL_DATA":
                real_score = sc
        results[sname] = {
            "avg": avg_score, "min": min_score, "median": median_score,
            "real": real_score, "details": scores
        }

    # Sort by avg score
    ranked = sorted(results.items(), key=lambda x: -x[1]["avg"])

    print("=" * 100)
    print(f"{'Strategy':<40} {'Avg':>8} {'Median':>8} {'Min':>8} {'Real':>8}")
    print("=" * 100)
    for name, r in ranked[:30]:
        real_str = f"{r['real']:8.4f}" if r['real'] is not None else "    N/A"
        print(f"{name:<40} {r['avg']:8.4f} {r['median']:8.4f} {r['min']:8.4f} {real_str}")

    # Show best strategy details
    best_name, best_r = ranked[0]
    print(f"\n{'='*60}")
    print(f"BEST OVERALL: {best_name}")
    print(f"Avg={best_r['avg']:.4f} Median={best_r['median']:.4f} Min={best_r['min']:.4f}")
    print(f"\nPer-scenario breakdown:")
    for scname, sc, sh, mdd, to in sorted(best_r["details"], key=lambda x: x[1]):
        print(f"  {scname:<30} score={sc:7.4f} sharpe={sh:7.3f} mdd={mdd:7.4f} turnover=${to:,.0f}")

    # Also show the best for real data specifically
    if real is not None:
        ranked_real = sorted(results.items(), key=lambda x: -(x[1]["real"] or -999))
        print(f"\n{'='*60}")
        print("TOP 10 ON REAL DATA:")
        for name, r in ranked_real[:10]:
            print(f"  {name:<40} real={r['real']:8.4f} avg={r['avg']:8.4f}")

    # Find best "robust" strategy: good avg AND good min
    ranked_robust = sorted(results.items(), key=lambda x: -(x[1]["avg"] + x[1]["min"]))
    print(f"\n{'='*60}")
    print("TOP 10 ROBUST (avg + min):")
    for name, r in ranked_robust[:10]:
        real_str = f"{r['real']:8.4f}" if r['real'] is not None else "    N/A"
        print(f"  {name:<40} avg={r['avg']:8.4f} min={r['min']:8.4f} real={real_str}")


if __name__ == "__main__":
    main()
