"""
Test three-tier strategy: BUY if bullish, HOLD if mild bear, SELL if strong bear.
Current adapt_36h buys when BTC >= -7%, which also buys in mild bears (bad).
Three-tier avoids buying in uncertain/mild bear conditions.
"""
import numpy as np
from simulate import (
    make_scenario, load_real_data, run_sim, N_BARS,
    PureHold, SwapAndHold, AdaptiveTrend, FEE, RESAMPLE
)
from collections import deque

# ---- Three-tier strategy ----
class ThreeTier:
    """
    Observe for `wait` bars, then:
      - BTC change >= buy_thr  -> BUY (swap ETH->BTC + buy BTC with fiat_pct of fiat)
      - BTC change <= sell_thr -> SELL all crypto
      - otherwise             -> DO NOTHING (hold initial position)
    """
    def __init__(self, wait, buy_thr=0.0, sell_thr=-0.07, fiat_pct=1.0):
        self.wait = wait
        self.buy_thr = buy_thr
        self.sell_thr = sell_thr
        self.fiat_pct = fiat_pct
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
            if mom >= self.buy_thr:
                self.action = "buy"
            elif mom <= self.sell_thr:
                self.action = "sell"
            else:
                self.action = None  # hold
                self.done = True
        if not self.decided:
            return []
        orders = []
        if self.action == "buy":
            if not self.swapped_eth and cx > 0 and bal["token_1"] > 1e-10:
                self.swapped_eth = True
                orders.append(("cross_sell", bal["token_1"]))
                return orders
            if bal["fiat"] > 100 and p2 > 0:
                spend = bal["fiat"] * self.fiat_pct * 0.99
                qty = spend / (p2 * (1 + FEE))
                orders.append(("buy_btc", qty))
                self.done = True
        elif self.action == "sell":
            if bal["token_2"] > 1e-10:
                orders.append(("sell_btc", bal["token_2"]))
            if bal["token_1"] > 1e-10:
                orders.append(("sell_eth", bal["token_1"]))
            self.done = True
        return orders


# ---- Build scenarios ----
SEEDS = 10
scenario_names = [
    "strong_bull", "mild_bull", "btc_bull_eth_flat",
    "strong_bear", "mild_bear", "btc_flat_eth_bear",
    "sideways_low_vol", "sideways_high_vol",
    "crash_recovery", "slow_bleed", "pump_dump",
]
bear_types = {"strong_bear", "mild_bear", "btc_flat_eth_bear", "slow_bleed"}
bull_types = {"strong_bull", "mild_bull", "btc_bull_eth_flat"}
side_types = {"sideways_low_vol", "sideways_high_vol", "crash_recovery", "pump_dump"}

all_scenarios = {}
for name in scenario_names:
    for s in range(SEEDS):
        key = f"{name}_s{s}"
        all_scenarios[key] = make_scenario(name, seed=s)

real = load_real_data()
if real is not None:
    all_scenarios["REAL_DATA"] = real

print(f"{len(all_scenarios)} scenarios ({SEEDS} seeds/type)\n")

# ---- Define strategies ----
strategies = {}
strategies["hold"] = lambda: PureHold()
strategies["swap_hold"] = lambda: SwapAndHold()
strategies["adapt_36h_-7%_OLD"] = lambda: AdaptiveTrend(36, -0.07)

# Three-tier variants
for wait in [36, 48, 72, 96]:
    for buy_thr in [0.0, 0.01, 0.02, -0.01, -0.02]:
        for sell_thr in [-0.05, -0.07, -0.10, -0.15]:
            key = f"3t_w{wait}_b{buy_thr}_s{sell_thr}"
            strategies[key] = lambda w=wait, bt=buy_thr, st=sell_thr: ThreeTier(w, bt, st, 1.0)
    # Also test with 50% fiat
    for buy_thr in [0.0, -0.02]:
        for sell_thr in [-0.07, -0.10]:
            key = f"3t_w{wait}_b{buy_thr}_s{sell_thr}_f0.5"
            strategies[key] = lambda w=wait, bt=buy_thr, st=sell_thr: ThreeTier(w, bt, st, 0.5)

print(f"Testing {len(strategies)} strategies...\n")

# ---- Run ----
results = []
for label, factory in strategies.items():
    scores = []
    bear_s, bull_s, side_s = [], [], []
    real_sc = "-"
    for sname, scenario in all_scenarios.items():
        strat = factory()
        sc, _, _, _ = run_sim(strat, scenario)
        scores.append(sc)
        base = sname.rsplit("_s", 1)[0] if sname != "REAL_DATA" else "REAL_DATA"
        if base in bear_types:
            bear_s.append(sc)
        elif base in bull_types:
            bull_s.append(sc)
        elif base in side_types:
            side_s.append(sc)
        if sname == "REAL_DATA":
            real_sc = sc

    results.append((
        label,
        np.mean(scores),
        min(scores),
        real_sc,
        np.mean(bear_s) if bear_s else 0,
        np.mean(bull_s) if bull_s else 0,
        np.mean(side_s) if side_s else 0,
    ))

# ---- Print sorted by balanced metric ----
def balanced(r):
    avg, mn, rsc, bear, bull = r[1], r[2], r[3], r[4], r[5]
    rv = rsc if isinstance(rsc, float) else 0
    return 0.3 * avg + 0.3 * bear + 0.25 * rv + 0.15 * mn

results.sort(key=balanced, reverse=True)

print(f"{'Strategy':<35} {'Avg':>7} {'Min':>7} {'Real':>7} {'Bear':>7} {'Bull':>7} {'Side':>7}")
print("=" * 95)
for r in results[:50]:
    name, avg, mn, rs, bear, bull, side = r
    rs_str = f"{rs:7.3f}" if isinstance(rs, float) else f"{rs:>7}"
    print(f"  {name:<33} {avg:7.3f} {mn:7.3f} {rs_str} {bear:7.3f} {bull:7.3f} {side:7.3f}")

# ---- Category rankings ----
for cat, key_fn in [
    ("AVG", lambda r: r[1]),
    ("BEAR", lambda r: r[4]),
    ("REAL", lambda r: r[3] if isinstance(r[3], float) else -999),
    ("BALANCED", balanced),
]:
    print(f"\n--- Best by {cat} ---")
    top = sorted(results, key=key_fn, reverse=True)[:5]
    for r in top:
        rs_str = f"{r[3]:.3f}" if isinstance(r[3], float) else str(r[3])
        print(f"  {r[0]:<33} avg={r[1]:7.3f} bear={r[4]:7.3f} real={rs_str}")
