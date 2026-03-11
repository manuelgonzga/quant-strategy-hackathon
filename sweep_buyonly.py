"""
Quick targeted test: buyonly with -7% threshold (same as current adapt)
to see if we can match adapt's real score while getting buyonly's bear robustness.
"""
import hashlib
import numpy as np
from simulate import (
    load_real_data, run_sim, N_BARS, generate_gbm,
    PureHold, SwapAndHold, AdaptiveTrend, FEE, RESAMPLE
)

def det_seed(name, seed):
    h = hashlib.sha256(f"{name}_{seed}".encode()).hexdigest()
    return int(h, 16) % (2**31)

def make_scenario_det(name, seed=0):
    np.random.seed(det_seed(name, seed))
    scenarios = {
        "strong_bull": (1.20, 0.60, 1.50, 0.80),
        "mild_bull": (0.40, 0.50, 0.50, 0.65),
        "btc_bull_eth_flat": (0.80, 0.55, 0.05, 0.70),
        "strong_bear": (-0.60, 0.70, -0.70, 0.85),
        "mild_bear": (-0.20, 0.50, -0.25, 0.65),
        "btc_flat_eth_bear": (0.05, 0.45, -0.50, 0.80),
        "sideways_low_vol": (0.02, 0.25, 0.03, 0.30),
        "sideways_high_vol": (0.0, 0.80, 0.0, 0.95),
        "crash_recovery": (-0.10, 0.90, -0.15, 1.00),
        "slow_bleed": (-0.35, 0.35, -0.40, 0.45),
        "pump_dump": (0.10, 1.20, 0.15, 1.40),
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

class BuyOnly:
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
                self.done = True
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

# Build scenarios
SEEDS = 20
scenario_names = [
    "strong_bull", "mild_bull", "btc_bull_eth_flat",
    "strong_bear", "mild_bear", "btc_flat_eth_bear",
    "sideways_low_vol", "sideways_high_vol",
    "crash_recovery", "slow_bleed", "pump_dump",
]
bear_types = {"strong_bear", "mild_bear", "btc_flat_eth_bear", "slow_bleed"}

all_scenarios = {}
for name in scenario_names:
    for seed in range(SEEDS):
        all_scenarios[f"{name}_s{seed}"] = make_scenario_det(name, seed)
real = load_real_data()
if real is not None:
    all_scenarios["REAL_DATA"] = real

# Focused comparison
strategies = {
    "hold": lambda: PureHold(),
    "swap_hold": lambda: SwapAndHold(),
    "adapt_36h_-7%": lambda: AdaptiveTrend(36, -0.07),
    # BuyOnly with -7% threshold (MATCHES adapt's buy condition, but NEVER sells)
    "buyonly_w36_t-0.07": lambda: BuyOnly(36, -0.07),
    # Also test nearby thresholds
    "buyonly_w36_t-0.06": lambda: BuyOnly(36, -0.06),
    "buyonly_w36_t-0.08": lambda: BuyOnly(36, -0.08),
    "buyonly_w36_t-0.10": lambda: BuyOnly(36, -0.10),
    # And the best from previous sweep
    "buyonly_w48_t-0.05": lambda: BuyOnly(48, -0.05),
    "buyonly_w48_t-0.07": lambda: BuyOnly(48, -0.07),
}

print(f"{len(all_scenarios)} scenarios, {len(strategies)} strategies\n")

print(f"{'Strategy':<25} {'Avg':>7} {'Min':>7} {'Real':>7} {'Bear':>7} {'Bull':>7}")
print("=" * 75)

for label, factory in sorted(strategies.items()):
    scores, bear_s, bull_s = [], [], []
    real_sc = None
    for sname, scenario in all_scenarios.items():
        strat = factory()
        sc, sh, mdd, turn = run_sim(strat, scenario)
        scores.append(sc)
        base = sname.rsplit("_s", 1)[0] if sname != "REAL_DATA" else "REAL_DATA"
        if base in bear_types:
            bear_s.append(sc)
        elif base in {"strong_bull", "mild_bull", "btc_bull_eth_flat"}:
            bull_s.append(sc)
        if sname == "REAL_DATA":
            real_sc = sc

    avg = np.mean(scores)
    mn = min(scores)
    bear = np.mean(bear_s) if bear_s else 0
    bull = np.mean(bull_s) if bull_s else 0
    rs_str = f"{real_sc:7.3f}" if real_sc is not None else "  N/A"
    bal = 0.4 * avg + 0.3 * bear + 0.3 * (real_sc or 0)
    print(f"  {label:<23} {avg:7.3f} {mn:7.3f} {rs_str} {bear:7.3f} {bull:7.3f}  bal={bal:.3f}")
