"""Focused sweep on the PartialAdaptive+sell family and long observation."""
import simulate as s
import numpy as np


class AdaptiveSell:
    """Observe, then: if bullish → buy with fiat_pct + swap ETH; if bearish → sell all crypto."""
    def __init__(self, wait, fiat_pct, sell_thr=0.0):
        self.wait = wait
        self.fiat_pct = fiat_pct
        self.sell_thr = sell_thr  # sell if mom < thr (0.0 = sell if any dip)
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

    all_scenarios = {}
    for name in scenario_names:
        for seed in range(5):
            key = f"{name}_s{seed}"
            np.random.seed(hash(key) % 2**31)
            all_scenarios[key] = s.make_scenario(name)
    real = s.load_real_data()
    if real:
        all_scenarios["REAL"] = real

    bear_types = {"strong_bear", "mild_bear", "btc_flat_eth_bear", "slow_bleed"}
    bull_types = {"strong_bull", "mild_bull", "btc_bull_eth_flat"}

    print(f"{len(all_scenarios)} scenarios\n")

    results = []
    # Baselines
    for lbl, f in [("hold", s.PureHold), ("swap_hold", s.SwapAndHold)]:
        scores, bear_s, bull_s, real_sc = [], [], [], None
        for scname, scdata in all_scenarios.items():
            sc, *_ = s.run_sim(f(), scdata)
            scores.append(sc)
            if scname == "REAL": real_sc = sc
            base = scname.rsplit("_s", 1)[0] if "_s" in scname else scname
            if base in bear_types: bear_s.append(sc)
            if base in bull_types: bull_s.append(sc)
        results.append((lbl, np.mean(scores), min(scores), real_sc,
                        np.mean(bear_s), np.mean(bull_s)))

    # Sweep
    for wait in [48, 72, 96, 120, 168]:
        for fiat_pct in [0.25, 0.5, 0.75, 1.0]:
            for sell_thr in [0.01, 0.0, -0.01, -0.02, -0.03]:
                lbl = f"w{wait}_f{fiat_pct}_t{sell_thr}"
                scores, bear_s, bull_s, real_sc = [], [], [], None
                for scname, scdata in all_scenarios.items():
                    strat = AdaptiveSell(wait, fiat_pct, sell_thr)
                    sc, *_ = s.run_sim(strat, scdata)
                    scores.append(sc)
                    if scname == "REAL": real_sc = sc
                    base = scname.rsplit("_s", 1)[0] if "_s" in scname else scname
                    if base in bear_types: bear_s.append(sc)
                    if base in bull_types: bull_s.append(sc)
                results.append((lbl, np.mean(scores), min(scores), real_sc,
                                np.mean(bear_s), np.mean(bull_s)))

    # Sort by balanced metric: high avg + tolerable bear + good real
    def balanced(r):
        _, avg, mn, rsc, bear, bull = r
        rsc = rsc if rsc is not None else avg
        return -(0.30 * avg + 0.35 * bear + 0.35 * rsc)

    results.sort(key=balanced)
    print(f"{'Strategy':<30} {'Avg':>7} {'Min':>7} {'Real':>7} {'Bear':>7} {'Bull':>7}")
    print("=" * 80)
    for name, avg, mn, rsc, bear, bull in results[:40]:
        rs = f"{rsc:.3f}" if rsc is not None else "  N/A"
        print(f"  {name:<28} {avg:7.3f} {mn:7.3f} {rs:>7} {bear:7.3f} {bull:7.3f}")

    # Find Pareto-optimal: no other strat dominates on ALL of (avg, bear, real)
    print(f"\n{'=' * 80}")
    print("PARETO FRONT (not dominated on avg, bear, real):")
    pareto = []
    for i, (n1, a1, m1, r1, b1, bu1) in enumerate(results):
        r1v = r1 if r1 else a1
        dominated = False
        for j, (n2, a2, m2, r2, b2, bu2) in enumerate(results):
            if i == j: continue
            r2v = r2 if r2 else a2
            if a2 >= a1 and b2 >= b1 and r2v >= r1v and (a2 > a1 or b2 > b1 or r2v > r1v):
                dominated = True
                break
        if not dominated:
            pareto.append((n1, a1, m1, r1, b1, bu1))

    for name, avg, mn, rsc, bear, bull in pareto[:15]:
        rs = f"{rsc:.3f}" if rsc is not None else "  N/A"
        print(f"  {name:<28} {avg:7.3f} {mn:7.3f} {rs:>7} {bear:7.3f} {bull:7.3f}")


if __name__ == "__main__":
    main()
