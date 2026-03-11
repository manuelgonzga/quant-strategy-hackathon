"""
Sweep to compare AdaptiveTrend (current) vs AdaptiveTrend+StopLoss
across scenarios, especially focusing on bear markets.
"""
import simulate as s
import numpy as np


class AdaptiveTrendSL:
    """Wait, decide, then protect with trailing stop-loss."""
    def __init__(self, wait_bars, sell_thr, stop_pct):
        self.wait = wait_bars
        self.sell_thr = sell_thr
        self.stop_pct = stop_pct
        self.step = 0
        self.first_btc = None
        self.decided = False
        self.action = None
        self.swapped_eth = False
        self.bought = False
        self.done = False
        self.equity_peak = None

    def on_data(self, p1, p2, cx, bal):
        self.step += 1
        if self.first_btc is None:
            self.first_btc = p2
        eq = bal["fiat"] + bal["token_1"] * p1 + bal["token_2"] * p2

        if self.done:
            return []

        # Phase 1: observe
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

        # Execute initial decision
        if self.action == "buy":
            if not self.swapped_eth and cx > 0 and bal["token_1"] > 1e-10:
                self.swapped_eth = True
                orders.append(("cross_sell", bal["token_1"]))
                return orders
            if not self.bought and bal["fiat"] > 100 and p2 > 0:
                self.bought = True
                qty = (bal["fiat"] * 0.99) / (p2 * (1 + s.FEE))
                orders.append(("buy_btc", qty))
                self.equity_peak = eq
                return orders

            # Phase 3: trailing stop-loss after buying
            if self.bought and self.equity_peak is not None:
                self.equity_peak = max(self.equity_peak, eq)
                dd = (eq - self.equity_peak) / self.equity_peak
                if dd < -self.stop_pct:
                    self.done = True
                    if bal["token_2"] > 1e-10:
                        orders.append(("sell_btc", bal["token_2"]))
                    return orders

        elif self.action == "sell":
            if bal["token_2"] > 1e-10:
                orders.append(("sell_btc", bal["token_2"]))
            if bal["token_1"] > 1e-10:
                orders.append(("sell_eth", bal["token_1"]))
            self.done = True

        return orders


# Also add to run_sim
def run_sim_custom(strategy, scenario):
    """Same as s.run_sim but works with AdaptiveTrendSL."""
    return s.run_sim(strategy, scenario)


def main():
    scenario_names = [
        "strong_bull", "mild_bull", "btc_bull_eth_flat",
        "strong_bear", "mild_bear", "btc_flat_eth_bear",
        "sideways_low_vol", "sideways_high_vol",
        "crash_recovery", "slow_bleed", "pump_dump",
    ]

    all_scenarios = {}
    for name in scenario_names:
        for seed in range(3):
            key = f"{name}_s{seed}"
            np.random.seed(hash(key) % 2**31)
            all_scenarios[key] = s.make_scenario(name)
    real = s.load_real_data()
    if real:
        all_scenarios["REAL"] = real

    print(f"{len(all_scenarios)} scenarios\n")

    # ── Show the problem: current strategy in bear markets ──
    print("=" * 80)
    print("CURRENT STRATEGY (AdaptiveTrend wait=36h, thr=-7%) PER SCENARIO TYPE:")
    print("=" * 80)
    for name in scenario_names:
        scores = []
        for seed in range(3):
            key = f"{name}_s{seed}"
            strat = s.AdaptiveTrend(36, -0.07)
            sc, sh, mdd, to = s.run_sim(strat, all_scenarios[key])
            scores.append(sc)
        avg = np.mean(scores)
        print(f"  {name:<25} avg_score={avg:8.4f}  {'*** BAD ***' if avg < 0 else ''}")
    # Real
    strat = s.AdaptiveTrend(36, -0.07)
    sc, sh, mdd, to = s.run_sim(strat, all_scenarios["REAL"])
    print(f"  {'REAL':<25} score={sc:8.4f}")

    # ── Now sweep AdaptiveTrend+StopLoss ──
    print(f"\n{'=' * 80}")
    print("SWEEP: AdaptiveTrend + Stop-Loss")
    print(f"{'=' * 80}")

    results = []
    for wait in [24, 36]:
        for thr in [-0.03, -0.05, -0.07]:
            for stop in [0.08, 0.10, 0.12, 0.15, 0.20, 999]:  # 999 = no stop
                scores = []
                per_type = {}
                real_sc = None
                for scname, scdata in all_scenarios.items():
                    strat = AdaptiveTrendSL(wait, thr, stop)
                    sc, sh, mdd, to = s.run_sim(strat, scdata)
                    scores.append(sc)
                    if scname == "REAL":
                        real_sc = sc
                    # Group by type
                    base = scname.rsplit("_s", 1)[0] if "_s" in scname else scname
                    per_type.setdefault(base, []).append(sc)

                avg = np.mean(scores)
                mn = min(scores)
                # Get avg for bear scenarios specifically
                bear_scores = []
                for k in ["strong_bear", "mild_bear", "btc_flat_eth_bear", "slow_bleed"]:
                    if k in per_type:
                        bear_scores.extend(per_type[k])
                bear_avg = np.mean(bear_scores) if bear_scores else 0

                bull_scores = []
                for k in ["strong_bull", "mild_bull", "btc_bull_eth_flat"]:
                    if k in per_type:
                        bull_scores.extend(per_type[k])
                bull_avg = np.mean(bull_scores) if bull_scores else 0

                stop_label = f"{stop:.0%}" if stop < 1 else "none"
                results.append((wait, thr, stop_label, avg, mn, real_sc, bear_avg, bull_avg))

    # Sort by avg
    results.sort(key=lambda x: -x[3])
    print(f"\n{'Strategy':<35} {'Avg':>7} {'Min':>7} {'Real':>7} {'Bear':>7} {'Bull':>7}")
    print("-" * 80)
    for w, t, sl, avg, mn, rsc, bear, bull in results[:25]:
        rs = f"{rsc:.3f}" if rsc else "N/A"
        label = f"w{w}_t{t}_sl{sl}"
        print(f"  {label:<33} {avg:7.3f} {mn:7.3f} {rs:>7} {bear:7.3f} {bull:7.3f}")

    # Also sort by bear performance
    results.sort(key=lambda x: -x[6])
    print(f"\n{'=' * 80}")
    print("TOP 15 FOR BEAR MARKETS:")
    print(f"{'Strategy':<35} {'Avg':>7} {'Min':>7} {'Real':>7} {'Bear':>7} {'Bull':>7}")
    print("-" * 80)
    for w, t, sl, avg, mn, rsc, bear, bull in results[:15]:
        rs = f"{rsc:.3f}" if rsc else "N/A"
        label = f"w{w}_t{t}_sl{sl}"
        print(f"  {label:<33} {avg:7.3f} {mn:7.3f} {rs:>7} {bear:7.3f} {bull:7.3f}")

    # Best balanced: avg weighted 50% overall + 25% bear + 25% bull
    results.sort(key=lambda x: -(0.4 * x[3] + 0.3 * x[6] + 0.3 * x[7]))
    print(f"\n{'=' * 80}")
    print("TOP 15 BALANCED (40% avg + 30% bear + 30% bull):")
    print(f"{'Strategy':<35} {'Avg':>7} {'Min':>7} {'Real':>7} {'Bear':>7} {'Bull':>7}")
    print("-" * 80)
    for w, t, sl, avg, mn, rsc, bear, bull in results[:15]:
        rs = f"{rsc:.3f}" if rsc else "N/A"
        label = f"w{w}_t{t}_sl{sl}"
        print(f"  {label:<33} {avg:7.3f} {mn:7.3f} {rs:>7} {bear:7.3f} {bull:7.3f}")


if __name__ == "__main__":
    main()
