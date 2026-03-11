import simulate as s
import numpy as np

scenario_names = [
    "strong_bull","mild_bull","btc_bull_eth_flat",
    "strong_bear","mild_bear","btc_flat_eth_bear",
    "sideways_low_vol","sideways_high_vol",
    "crash_recovery","slow_bleed","pump_dump",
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

print(f"{len(all_scenarios)} scenarios")

# Also test swap_hold and hold as baselines
for label, factory in [("hold", s.PureHold), ("swap_hold", s.SwapAndHold)]:
    scores = []
    real_sc = None
    for scname, scdata in all_scenarios.items():
        strat = factory()
        sc, sh, mdd, to = s.run_sim(strat, scdata)
        scores.append(sc)
        if scname == "REAL":
            real_sc = sc
    avg = np.mean(scores)
    mn = min(scores)
    rs = f"{real_sc:.4f}" if real_sc else "N/A"
    print(f"{label:<28} avg={avg:8.4f} min={mn:8.4f} real={rs:>8}")

# AdaptiveTrend sweep
results = []
for wait in [6, 12, 24, 36, 48, 72]:
    for thr in [-0.02, -0.03, -0.05, -0.07, -0.10, -0.15, -0.20]:
        scores = []
        real_sc = None
        for scname, scdata in all_scenarios.items():
            strat = s.AdaptiveTrend(wait, thr)
            sc, sh, mdd, to = s.run_sim(strat, scdata)
            scores.append(sc)
            if scname == "REAL":
                real_sc = sc
        avg = np.mean(scores)
        mn = min(scores)
        results.append((wait, thr, avg, mn, real_sc))

# Sort by avg
results.sort(key=lambda x: -x[2])
print("\nSorted by AVG:")
for w, t, avg, mn, rsc in results[:15]:
    rs = f"{rsc:.4f}" if rsc else "N/A"
    print(f"  wait={w:>3} thr={t:>6} avg={avg:8.4f} min={mn:8.4f} real={rs:>8}")

# Sort by robust (avg + min)
results.sort(key=lambda x: -(x[2] + x[3]))
print("\nSorted by ROBUST (avg+min):")
for w, t, avg, mn, rsc in results[:15]:
    rs = f"{rsc:.4f}" if rsc else "N/A"
    print(f"  wait={w:>3} thr={t:>6} avg={avg:8.4f} min={mn:8.4f} real={rs:>8}")
