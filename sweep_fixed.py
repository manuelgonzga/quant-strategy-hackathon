"""
FIXED sweep: properly generates different scenarios per seed.
Tests AdaptiveSell strategy family across many market conditions.
"""
import simulate as s
import numpy as np


class AdaptiveSell:
    """Observe, then: if bullish -> buy BTC; if bearish -> sell all crypto."""
    def __init__(self, wait, fiat_pct, sell_thr=0.0):
        self.wait = wait
        self.fiat_pct = fiat_pct
        self.sell_thr = sell_thr
        self.step = 0
        self.first_btc = None
        self.decided = False
        self.action = None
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
            if mom >= self.sell_thr:
                self.action = "buy"
            else:
                self.action = "sell"
        if not self.decided:
            return []
        orders = []
        if self.action == "buy":
            if not self.swapped and cx > 0 and bal["token_1"] > 1e-10:
                self.swapped = True
                orders.append(("cross_sell", bal["token_1"]))
                return orders
            if bal["fiat"] > 100 and p2 > 0:
                spend = bal["fiat"] * self.fiat_pct * 0.99
                qty = spend / (p2 * (1 + s.FEE))
                orders.append(("buy_btc", qty))
                self.done = True
        elif self.action == "sell":
            if bal["token_2"] > 1e-10:
                orders.append(("sell_btc", bal["token_2"]))
            if bal["token_1"] > 1e-10:
                orders.append(("sell_eth", bal["token_1"]))
            self.done = True
        return orders


def main():
    scenario_names = [
        "strong_bull", "mild_bull", "btc_bull_eth_flat",
        "strong_bear", "mild_bear", "btc_flat_eth_bear",
        "sideways_low_vol", "sideways_high_vol",
        "crash_recovery", "slow_bleed", "pump_dump",
    ]

    N_SEEDS = 10  # 10 seeds for statistical reliability

    all_scenarios = {}
    for name in scenario_names:
        for seed in range(N_SEEDS):
            key = f"{name}_s{seed}"
            all_scenarios[key] = s.make_scenario(name, seed=seed)
    real = s.load_real_data()
    if real:
        all_scenarios["REAL"] = real

    bear_types = {"strong_bear", "mild_bear", "btc_flat_eth_bear", "slow_bleed"}
    bull_types = {"strong_bull", "mild_bull", "btc_bull_eth_flat"}
    side_types = {"sideways_low_vol", "sideways_high_vol"}

    print(f"{len(all_scenarios)} scenarios ({N_SEEDS} seeds/type)\n")

    # Verify scenarios are actually different
    sc_test = all_scenarios.get("strong_bear_s0", {}).get("btc", np.array([]))
    sc_test2 = all_scenarios.get("strong_bear_s1", {}).get("btc", np.array([]))
    if len(sc_test) > 0 and len(sc_test2) > 0:
        diff = abs(sc_test[-1] - sc_test2[-1])
        print(f"Verification: strong_bear s0 final BTC=${sc_test[-1]:.0f}, s1=${sc_test2[-1]:.0f}, diff=${diff:.0f}")
        if diff < 1:
            print("WARNING: Seeds produce identical scenarios! Bug not fixed!")
        else:
            print("OK: Seeds produce different scenarios.\n")

    strategies = {}

    # Baselines
    strategies["hold"] = lambda: s.PureHold()
    strategies["swap_hold_allin"] = lambda: s.SwapAndHold()
    strategies["adapt_36h_-7%_OLD"] = lambda: s.AdaptiveTrend(36, -0.07)

    # Main sweep: AdaptiveSell
    for wait in [36, 48, 72, 96, 120, 168, 240]:
        for fiat_pct in [0.5, 0.75, 1.0]:
            for sell_thr in [0.01, 0.0, -0.01, -0.02, -0.03, -0.05]:
                k = f"w{wait}_f{fiat_pct}_t{sell_thr}"
                strategies[k] = lambda w=wait, f=fiat_pct, t=sell_thr: AdaptiveSell(w, f, t)

    print(f"Testing {len(strategies)} strategies...\n")

    results = []
    for sname, sfactory in strategies.items():
        scores, bear_s, bull_s, side_s, real_sc = [], [], [], [], None
        for scname, scenario in all_scenarios.items():
            strat = sfactory()
            sc, *_ = s.run_sim(strat, scenario)
            scores.append(sc)
            if scname == "REAL":
                real_sc = sc
            base = scname.rsplit("_s", 1)[0] if "_s" in scname else scname
            if base in bear_types:
                bear_s.append(sc)
            elif base in bull_types:
                bull_s.append(sc)
            elif base in side_types:
                side_s.append(sc)

        avg = np.mean(scores)
        mn = min(scores)
        bear = np.mean(bear_s) if bear_s else 0
        bull = np.mean(bull_s) if bull_s else 0
        side = np.mean(side_s) if side_s else 0
        results.append((sname, avg, mn, real_sc, bear, bull, side))

    # Sort by balanced: good overall + good in bear + good real
    def balanced(r):
        _, avg, mn, rsc, bear, bull, side = r
        rsc = rsc if rsc is not None else avg
        return -(0.30 * avg + 0.30 * bear + 0.20 * rsc + 0.20 * mn)

    results.sort(key=balanced)
    hdr = f"{'Strategy':<30} {'Avg':>7} {'Min':>7} {'Real':>7} {'Bear':>7} {'Bull':>7} {'Side':>7}"
    print(hdr)
    print("=" * len(hdr))
    for name, avg, mn, rsc, bear, bull, side in results[:40]:
        rs = f"{rsc:.3f}" if rsc is not None else "  N/A"
        print(f"  {name:<28} {avg:7.3f} {mn:7.3f} {rs:>7} {bear:7.3f} {bull:7.3f} {side:7.3f}")

    # Show best per criterion
    print(f"\n--- Best by AVG ---")
    results.sort(key=lambda x: -x[1])
    for r in results[:5]:
        rs = f"{r[3]:.3f}" if r[3] else "N/A"
        print(f"  {r[0]:<28} avg={r[1]:7.3f} bear={r[4]:7.3f} real={rs}")

    print(f"\n--- Best by BEAR ---")
    results.sort(key=lambda x: -x[4])
    for r in results[:5]:
        rs = f"{r[3]:.3f}" if r[3] else "N/A"
        print(f"  {r[0]:<28} avg={r[1]:7.3f} bear={r[4]:7.3f} real={rs}")

    print(f"\n--- Best by WORST CASE (min) ---")
    results.sort(key=lambda x: -x[2])
    for r in results[:5]:
        rs = f"{r[3]:.3f}" if r[3] else "N/A"
        print(f"  {r[0]:<28} avg={r[1]:7.3f} min={r[2]:7.3f} bear={r[4]:7.3f} real={rs}")

    print(f"\n--- Best by REAL ---")
    results.sort(key=lambda x: -(x[3] or -999))
    for r in results[:5]:
        rs = f"{r[3]:.3f}" if r[3] else "N/A"
        print(f"  {r[0]:<28} avg={r[1]:7.3f} bear={r[4]:7.3f} real={rs}")


if __name__ == "__main__":
    main()
