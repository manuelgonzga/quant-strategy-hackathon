"""
Sweep focused on finding a universally robust strategy.
Tests: longer observation, dual checkpoints, partial allocation, SMA-based.
"""
import simulate as s
import numpy as np
from collections import deque


class DualCheckpoint:
    """Two decision points: early (fast signal) and late (slow confirmation)."""
    def __init__(self, check1, check2, thr_fast, thr_slow):
        self.check1 = check1  # bars to first check
        self.check2 = check2  # bars to second check
        self.thr_fast = thr_fast  # threshold for acting at check1
        self.thr_slow = thr_slow  # threshold for acting at check2
        self.step = 0
        self.first_btc = None
        self.phase = "observe1"  # observe1 -> act1/observe2 -> act2/done
        self.action = None
        self.swapped = False
        self.bought = False
        self.done = False

    def on_data(self, p1, p2, cx, bal):
        self.step += 1
        if self.first_btc is None:
            self.first_btc = p2
        if self.done:
            return []

        mom = (p2 - self.first_btc) / self.first_btc
        orders = []

        if self.phase == "observe1" and self.step >= self.check1:
            if mom > self.thr_fast:
                self.action = "buy"
                self.phase = "act"
            elif mom < -self.thr_fast:
                self.action = "sell"
                self.phase = "act"
            else:
                self.phase = "observe2"

        if self.phase == "observe2" and self.step >= self.check2:
            if mom >= self.thr_slow:
                self.action = "buy"
            else:
                self.action = "sell"
            self.phase = "act"

        if self.phase == "act":
            if self.action == "buy":
                if not self.swapped and cx > 0 and bal["token_1"] > 1e-10:
                    self.swapped = True
                    orders.append(("cross_sell", bal["token_1"]))
                    return orders
                if not self.bought and bal["fiat"] > 100 and p2 > 0:
                    self.bought = True
                    qty = (bal["fiat"] * 0.99) / (p2 * (1 + s.FEE))
                    orders.append(("buy_btc", qty))
                    self.done = True
            elif self.action == "sell":
                if bal["token_2"] > 1e-10:
                    orders.append(("sell_btc", bal["token_2"]))
                if bal["token_1"] > 1e-10:
                    orders.append(("sell_eth", bal["token_1"]))
                self.done = True
        return orders


class SMADecision:
    """Wait for SMA to form, then ONE decision based on price vs SMA."""
    def __init__(self, sma_len, margin):
        self.sma_len = sma_len
        self.margin = margin
        self.prices = deque(maxlen=sma_len)
        self.sma_sum = 0.0
        self.sma_count = 0
        self.decided = False
        self.action = None
        self.swapped = False
        self.bought = False
        self.done = False

    def on_data(self, p1, p2, cx, bal):
        if self.sma_count >= self.sma_len:
            self.sma_sum -= self.prices[-self.sma_len]
        self.prices.append(p2)
        self.sma_sum += p2
        self.sma_count = min(self.sma_count + 1, self.sma_len)

        if self.done:
            return []
        orders = []

        if not self.decided and self.sma_count >= self.sma_len:
            sma = self.sma_sum / self.sma_count
            self.decided = True
            if p2 > sma * (1 + self.margin):
                self.action = "buy"
            elif p2 < sma * (1 - self.margin):
                self.action = "sell"
            else:
                self.action = None
                self.done = True

        if self.action == "buy":
            if not self.swapped and cx > 0 and bal["token_1"] > 1e-10:
                self.swapped = True
                orders.append(("cross_sell", bal["token_1"]))
                return orders
            if not self.bought and bal["fiat"] > 100 and p2 > 0:
                self.bought = True
                qty = (bal["fiat"] * 0.99) / (p2 * (1 + s.FEE))
                orders.append(("buy_btc", qty))
                self.done = True
        elif self.action == "sell":
            if bal["token_2"] > 1e-10:
                orders.append(("sell_btc", bal["token_2"]))
            if bal["token_1"] > 1e-10:
                orders.append(("sell_eth", bal["token_1"]))
            self.done = True

        return orders


class LongObserveAdaptive:
    """Same as AdaptiveTrend but with longer observation and more sensitive threshold."""
    def __init__(self, wait_bars, sell_thr):
        self.wait = wait_bars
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
                qty = (bal["fiat"] * 0.99) / (p2 * (1 + s.FEE))
                orders.append(("buy_btc", qty))
                self.done = True
        elif self.action == "sell":
            if bal["token_2"] > 1e-10:
                orders.append(("sell_btc", bal["token_2"]))
            if bal["token_1"] > 1e-10:
                orders.append(("sell_eth", bal["token_1"]))
            self.done = True
        return orders


class PartialAdaptive:
    """Observe, then allocate a FRACTION to BTC based on confidence.
    If very bullish → high allocation. If mildly bearish → low/zero."""
    def __init__(self, wait_bars, bull_alloc, bear_sell):
        self.wait = wait_bars
        self.bull_alloc = bull_alloc  # fraction of fiat to put in BTC if bullish
        self.bear_sell = bear_sell    # if True, sell crypto when bearish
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
            if mom >= 0:
                self.action = "buy"
            elif self.bear_sell:
                self.action = "sell"
            else:
                self.action = None
                self.done = True

        if not self.decided:
            return []

        orders = []
        if self.action == "buy":
            if not self.swapped and cx > 0 and bal["token_1"] > 1e-10:
                self.swapped = True
                orders.append(("cross_sell", bal["token_1"]))
                return orders
            if bal["fiat"] > 100 and p2 > 0:
                spend = bal["fiat"] * self.bull_alloc * 0.99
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


def run_all():
    scenario_names = [
        "strong_bull", "mild_bull", "btc_bull_eth_flat",
        "strong_bear", "mild_bear", "btc_flat_eth_bear",
        "sideways_low_vol", "sideways_high_vol",
        "crash_recovery", "slow_bleed", "pump_dump",
    ]

    all_scenarios = {}
    for name in scenario_names:
        for seed in range(5):  # 5 seeds for stability
            key = f"{name}_s{seed}"
            np.random.seed(hash(key) % 2**31)
            all_scenarios[key] = s.make_scenario(name)
    real = s.load_real_data()
    if real:
        all_scenarios["REAL"] = real

    print(f"{len(all_scenarios)} scenarios\n")

    strategies = {}

    # Baselines
    strategies["hold"] = lambda: s.PureHold()
    strategies["swap_hold_allin"] = lambda: s.SwapAndHold()

    # Current best
    strategies["adapt_36h_-7%"] = lambda: s.AdaptiveTrend(36, -0.07)

    # Long observation adaptive
    for wait in [120, 168, 240, 336]:
        for thr in [0.0, -0.01, -0.02, -0.03, -0.05]:
            k = f"longobs_{wait}h_t{thr}"
            strategies[k] = lambda w=wait, t=thr: LongObserveAdaptive(w, t)

    # Dual checkpoint
    for c1 in [48, 72]:
        for c2 in [168, 336]:
            for tf in [0.03, 0.05]:
                for ts in [0.0, -0.02]:
                    k = f"dual_{c1}_{c2}_f{tf}_s{ts}"
                    strategies[k] = lambda a=c1, b=c2, f=tf, sl=ts: DualCheckpoint(a, b, f, sl)

    # SMA-based single decision
    for sma in [120, 168, 240, 336]:
        for margin in [0.0, 0.01, 0.02]:
            k = f"sma1_{sma}_m{margin}"
            strategies[k] = lambda sl=sma, m=margin: SMADecision(sl, m)

    # Partial adaptive (buy fraction, sell in bear)
    for wait in [72, 168]:
        for alloc in [0.5, 0.75, 1.0]:
            for bear_sell in [True, False]:
                bs = "sell" if bear_sell else "hold"
                k = f"partadapt_{wait}_{alloc}_{bs}"
                strategies[k] = lambda w=wait, a=alloc, b=bear_sell: PartialAdaptive(w, a, b)

    print(f"Testing {len(strategies)} strategies...\n")

    bear_types = {"strong_bear", "mild_bear", "btc_flat_eth_bear", "slow_bleed"}
    bull_types = {"strong_bull", "mild_bull", "btc_bull_eth_flat"}

    results = []
    for sname, sfactory in strategies.items():
        scores = []
        bear_scores = []
        bull_scores = []
        real_sc = None
        for scname, scenario in all_scenarios.items():
            strat = sfactory()
            sc, sh, mdd, to = s.run_sim(strat, scenario)
            scores.append(sc)
            if scname == "REAL":
                real_sc = sc
            base = scname.rsplit("_s", 1)[0] if "_s" in scname else scname
            if base in bear_types:
                bear_scores.append(sc)
            if base in bull_types:
                bull_scores.append(sc)

        avg = np.mean(scores)
        mn = min(scores)
        bear = np.mean(bear_scores) if bear_scores else 0
        bull = np.mean(bull_scores) if bull_scores else 0
        results.append((sname, avg, mn, real_sc, bear, bull))

    # Print sorted by balanced metric: good avg, tolerable bear, good real
    # Weighted: 40% avg + 30% bear + 30% real (if available)
    def rank_key(r):
        name, avg, mn, real_sc, bear, bull = r
        r_sc = real_sc if real_sc is not None else avg
        return -(0.35 * avg + 0.35 * bear + 0.30 * r_sc)

    results.sort(key=rank_key)
    print(f"{'Strategy':<35} {'Avg':>7} {'Min':>7} {'Real':>7} {'Bear':>7} {'Bull':>7}")
    print("=" * 84)
    for name, avg, mn, rsc, bear, bull in results[:35]:
        rs = f"{rsc:.3f}" if rsc is not None else "  N/A"
        print(f"  {name:<33} {avg:7.3f} {mn:7.3f} {rs:>7} {bear:7.3f} {bull:7.3f}")

    # Which strategy has the best MIN score (worst case)?
    results.sort(key=lambda x: -x[2])
    print(f"\n{'=' * 84}")
    print("TOP 10 BY WORST-CASE (min score):")
    for name, avg, mn, rsc, bear, bull in results[:10]:
        rs = f"{rsc:.3f}" if rsc is not None else "  N/A"
        print(f"  {name:<33} {avg:7.3f} {mn:7.3f} {rs:>7} {bear:7.3f} {bull:7.3f}")

    # Best in bear
    results.sort(key=lambda x: -x[4])
    print(f"\n{'=' * 84}")
    print("TOP 10 IN BEAR MARKETS:")
    for name, avg, mn, rsc, bear, bull in results[:10]:
        rs = f"{rsc:.3f}" if rsc is not None else "  N/A"
        print(f"  {name:<33} {avg:7.3f} {mn:7.3f} {rs:>7} {bear:7.3f} {bull:7.3f}")


if __name__ == "__main__":
    run_all()
