"""
FINAL definitive sweep with deterministic seeding.
Compares: hold, swap_hold, adapt_36h (current), and three-tier variants.
Uses hashlib for reproducible seeds across runs.
"""
import hashlib
import numpy as np
from simulate import (
    load_real_data, run_sim, N_BARS, generate_gbm,
    PureHold, SwapAndHold, AdaptiveTrend, FEE, RESAMPLE, MINUTES_PER_YEAR
)

# ---- Deterministic seed ----
def det_seed(name, seed):
    """Deterministic seed via SHA256, independent of PYTHONHASHSEED."""
    h = hashlib.sha256(f"{name}_{seed}".encode()).hexdigest()
    return int(h, 16) % (2**31)

# ---- Scenario generation (copy of simulate.make_scenario but with det_seed) ----
def make_scenario_det(name, seed=0):
    np.random.seed(det_seed(name, seed))
    scenarios = {
        "strong_bull":       (1.20, 0.60, 1.50, 0.80),
        "mild_bull":         (0.40, 0.50, 0.50, 0.65),
        "btc_bull_eth_flat": (0.80, 0.55, 0.05, 0.70),
        "strong_bear":       (-0.60, 0.70, -0.70, 0.85),
        "mild_bear":         (-0.20, 0.50, -0.25, 0.65),
        "btc_flat_eth_bear": (0.05, 0.45, -0.50, 0.80),
        "sideways_low_vol":  (0.02, 0.25, 0.03, 0.30),
        "sideways_high_vol": (0.0, 0.80, 0.0, 0.95),
        "crash_recovery":    (-0.10, 0.90, -0.15, 1.00),
        "slow_bleed":        (-0.35, 0.35, -0.40, 0.45),
        "pump_dump":         (0.10, 1.20, 0.15, 1.40),
    }
    mu_btc, sig_btc, mu_eth, sig_eth = scenarios.get(name, (0.1, 0.5, 0.1, 0.7))
    btc = generate_gbm(N_BARS, mu_btc, sig_btc, 84000)
    eth = generate_gbm(N_BARS, mu_eth, sig_eth, 2300)
    cross = eth / btc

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


# ---- Three-tier strategy ----
class ThreeTier:
    """
    Observe, then: buy if bullish, sell if very bearish, HOLD if uncertain.
    """
    def __init__(self, wait, buy_thr=0.0, sell_thr=-0.07):
        self.wait = wait
        self.buy_thr = buy_thr
        self.sell_thr = sell_thr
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
                self.action = None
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


# ---- Build scenarios ----
SEEDS = 20  # more seeds for stability
scenario_names = [
    "strong_bull", "mild_bull", "btc_bull_eth_flat",
    "strong_bear", "mild_bear", "btc_flat_eth_bear",
    "sideways_low_vol", "sideways_high_vol",
    "crash_recovery", "slow_bleed", "pump_dump",
]
bear_types = {"strong_bear", "mild_bear", "btc_flat_eth_bear", "slow_bleed"}
bull_types = {"strong_bull", "mild_bull", "btc_bull_eth_flat"}

all_scenarios = {}
for name in scenario_names:
    for seed in range(SEEDS):
        key = f"{name}_s{seed}"
        all_scenarios[key] = make_scenario_det(name, seed)

real = load_real_data()
if real is not None:
    all_scenarios["REAL_DATA"] = real

print(f"{len(all_scenarios)} scenarios ({SEEDS} seeds/type)")

# Verify determinism
s0 = all_scenarios.get("strong_bear_s0", {}).get("btc", np.array([]))
s1 = all_scenarios.get("strong_bear_s1", {}).get("btc", np.array([]))
if len(s0) > 0 and len(s1) > 0:
    print(f"Verify: strong_bear s0 end=${s0[-1]:.0f}, s1 end=${s1[-1]:.0f} (diff=${abs(s0[-1]-s1[-1]):.0f})")

# ---- Define strategies ----
strategies = {}

# Baselines
strategies["hold"] = lambda: PureHold()
strategies["swap_hold"] = lambda: SwapAndHold()
strategies["adapt_36h_-7%"] = lambda: AdaptiveTrend(36, -0.07)

# Three-tier: key params
for wait in [36, 48, 72]:
    for buy_thr in [0.0, 0.01, 0.02, -0.01]:
        for sell_thr in [-0.07, -0.10, -0.15]:
            key = f"3t_w{wait}_b{buy_thr}_s{sell_thr}"
            strategies[key] = lambda w=wait, bt=buy_thr, st=sell_thr: ThreeTier(w, bt, st)

# AdaptiveBuyOnly: buy if up, otherwise hold (never sell)
class BuyOnly:
    """Observe, buy if bullish, else do absolutely nothing."""
    def __init__(self, wait, thr=0.0):
        self.wait = wait
        self.thr = thr
        self.step = 0
        self.first_btc = None
        self.decided = False
        self.swapped = False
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
            if mom < self.thr:
                self.done = True  # hold, no action
                return []
        if not self.decided:
            return []
        orders = []
        if not self.swapped and cx > 0 and bal["token_1"] > 1e-10:
            self.swapped = True
            orders.append(("cross_sell", bal["token_1"]))
            return orders
        if bal["fiat"] > 100 and p2 > 0:
            qty = (bal["fiat"] * 0.99) / (p2 * (1 + FEE))
            orders.append(("buy_btc", qty))
            self.done = True
        return orders

for wait in [36, 48, 72]:
    for thr in [0.0, -0.02, -0.05]:
        strategies[f"buyonly_w{wait}_t{thr}"] = lambda w=wait, t=thr: BuyOnly(w, t)

print(f"Testing {len(strategies)} strategies...\n")

# ---- Run ----
results = []
for label, factory in strategies.items():
    scores = []
    bear_s, bull_s = [], []
    real_sc = None
    for sname, scenario in all_scenarios.items():
        strat = factory()
        sc, sh, mdd, turn = run_sim(strat, scenario)
        scores.append(sc)
        base = sname.rsplit("_s", 1)[0] if sname != "REAL_DATA" else "REAL_DATA"
        if base in bear_types:
            bear_s.append(sc)
        elif base in bull_types:
            bull_s.append(sc)
        if sname == "REAL_DATA":
            real_sc = sc

    results.append((
        label,
        np.mean(scores),
        min(scores),
        real_sc if real_sc is not None else 0,
        np.mean(bear_s) if bear_s else 0,
        np.mean(bull_s) if bull_s else 0,
    ))

# ---- Sort by balanced: 40% avg + 30% bear + 30% real ----
def balanced(r):
    _, avg, mn, rsc, bear, bull = r
    return 0.40 * avg + 0.30 * bear + 0.30 * rsc

results.sort(key=balanced, reverse=True)

print(f"{'Strategy':<30} {'Avg':>7} {'Min':>7} {'Real':>7} {'Bear':>7} {'Bull':>7}")
print("=" * 82)
for r in results:
    name, avg, mn, rs, bear, bull = r
    rs_str = f"{rs:7.3f}" if rs else "  N/A"
    bal = balanced(r)
    print(f"  {name:<28} {avg:7.3f} {mn:7.3f} {rs_str} {bear:7.3f} {bull:7.3f}  bal={bal:6.3f}")

# ---- Category rankings ----
for cat, key_fn in [
    ("AVG", lambda r: r[1]),
    ("BEAR", lambda r: r[4]),
    ("REAL", lambda r: r[3]),
    ("BALANCED (40% avg + 30% bear + 30% real)", balanced),
]:
    print(f"\n--- Best by {cat} ---")
    top = sorted(results, key=key_fn, reverse=True)[:7]
    for r in top:
        rs_str = f"{r[3]:.3f}" if r[3] else "N/A"
        bal = balanced(r)
        print(f"  {r[0]:<28} avg={r[1]:7.3f} bear={r[4]:7.3f} real={rs_str:>7} bal={bal:6.3f}")
