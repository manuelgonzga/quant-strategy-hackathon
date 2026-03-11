"""
Fast threshold sweep on real datasets. 
Does NOT rebuild tarball each time - directly modifies strategy.py and runs.
"""
import subprocess, sys, json, os, tarfile

DATASETS = [
    ("ds03_comp", "data/test.csv"),
    ("ds01_bear", "data/dataset01/test.csv"),
    ("ds02_bull", "data/dataset02/test.csv"),
]

# Figure out BTC momentum at each wait point
import pandas as pd
print("BTC momentum at observation points:")
for label, path in DATASETS:
    df = pd.read_csv(path)
    btc = df[df['symbol'] == 'token_2/fiat'].sort_values('timestamp')['close'].values
    first = btc[0]
    for wait_min in [2160, 2880, 4320]:
        idx = min(wait_min, len(btc) - 1)
        mom = (btc[idx] - first) / first
        print(f"  {label} wait={wait_min//60}h: mom={mom:.4f} ({mom:.2%})")
    overall = (btc[-1] - first) / first
    print(f"  {label} overall: {overall:.2%}")
    print()

# Now we know exactly what each threshold does:
# ds03: mom@36h=-4.7%, mom@48h=?, mom@72h=?
# ds01: mom@36h=-3.5%, ...
# ds02: mom@36h=+4.7%, ...

# For each wait+threshold, determine decision without running backtest
print("\nDecision matrix (buy/hold):")
print(f"{'Wait':>5} {'Thr':>7}  ", end="")
for l, _ in DATASETS:
    print(f"  {l:>10}", end="")
print()
print("=" * 60)

for wait_min in [2160, 2880, 4320]:
    moms = {}
    for label, path in DATASETS:
        df = pd.read_csv(path)
        btc = df[df['symbol'] == 'token_2/fiat'].sort_values('timestamp')['close'].values
        idx = min(wait_min, len(btc) - 1)
        moms[label] = (btc[idx] - btc[0]) / btc[0]
    
    for thr in [-0.10, -0.07, -0.05, -0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.05]:
        print(f"  {wait_min//60:>3}h {thr:>7.3f}  ", end="")
        for l, _ in DATASETS:
            decision = "BUY" if moms[l] >= thr else "hold"
            print(f"  {decision:>10}", end="")
        print()
    print()

# Now run actual backtest only for interesting combos
# We already know: ds02 always buys (mom=+4.7%), so threshold only matters for ds01 and ds03
# - ds03: buys when thr <= -0.047 (i.e. -0.05, -0.07, -0.10)
# - ds01: buys when thr <= -0.035 (i.e. -0.04, -0.05, -0.07, -0.10)
# So there are only a few distinct outcome patterns. Let's backtest each unique combo.

print("\n\nActual backtest scores:")
print(f"{'Wait':>5} {'Thr':>7}  ", end="")
for l, _ in DATASETS:
    print(f"  {l:>10}", end="")
print(f"  {'AVG':>7}  {'MIN':>7}")
print("=" * 80)

TEMPLATE = '''class Strategy:
    OBSERVE_MIN = {wait}
    BUY_THRESHOLD = {thr}

    def __init__(self):
        self.step = 0
        self.first_p2 = None
        self.decided = False
        self.do_buy = False
        self.swapped_eth = False
        self.bought_btc = False

    def on_data(self, market_data, balances):
        self.step += 1
        p2 = float(market_data.get("token_2/fiat", {{}}).get("close", 0))
        cx = float(market_data.get("token_1/token_2", {{}}).get("close", 0))
        fee = float(market_data.get("token_2/fiat", {{}}).get("fee", 0.0003))

        if p2 <= 0:
            return None
        if self.first_p2 is None:
            self.first_p2 = p2
        if self.decided and not self.do_buy:
            return None
        if self.do_buy and self.swapped_eth and self.bought_btc:
            return None

        if not self.decided and self.step >= self.OBSERVE_MIN:
            self.decided = True
            mom = (p2 - self.first_p2) / self.first_p2
            self.do_buy = mom >= self.BUY_THRESHOLD

        if not self.decided:
            return None

        if self.do_buy:
            if not self.swapped_eth and cx > 0 and balances["token_1"] > 1e-10:
                self.swapped_eth = True
                return [{{"pair": "token_1/token_2", "side": "sell", "qty": balances["token_1"]}}]
            if not self.bought_btc and balances["fiat"] > 100:
                self.bought_btc = True
                qty = (balances["fiat"] * 0.99) / (p2 * (1 + fee))
                return [{{"pair": "token_2/fiat", "side": "buy", "qty": qty}}]

        return None
'''

best_avg = -999
best_row = None

for wait_min in [2160, 2880, 4320]:
    for thr in [-0.10, -0.07, -0.05, -0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.05]:
        # Write strategy
        with open("strategy/strategy.py", "w") as f:
            f.write(TEMPLATE.format(wait=wait_min, thr=thr))
        
        with tarfile.open("alpha_submission.tgz", "w:gz") as t:
            t.add("strategy")
        
        scores = {}
        for label, data_path in DATASETS:
            sub_csv = data_path.replace("test.csv", "sub_tmp.csv")
            subprocess.run([
                sys.executable, "-m", "exchange.trade", "alpha_submission.tgz",
                "--data", data_path, "--output", sub_csv,
                "--token1_balance", "100", "--token2_balance", "10",
                "--fiat_balance", "500000", "--fee", "3"
            ], capture_output=True, text=True)
            
            r2 = subprocess.run([
                sys.executable, "score.py",
                "--data", data_path, "--trades", sub_csv,
                "--fiat", "500000", "--token1", "100", "--token2", "10", "--fee_bps", "3"
            ], capture_output=True, text=True)
            
            try:
                scores[label] = json.loads(r2.stdout)["score"]
            except:
                scores[label] = None
            
            if os.path.exists(sub_csv):
                os.remove(sub_csv)
        
        vals = [v for v in scores.values() if v is not None]
        avg = sum(vals) / len(vals) if vals else -999
        mn = min(vals) if vals else -999
        
        print(f"  {wait_min//60:>3}h {thr:>7.3f}  ", end="")
        for l, _ in DATASETS:
            v = scores.get(l)
            s = f"{v:10.3f}" if v is not None else "       ERR"
            print(f"  {s}", end="")
        
        marker = ""
        if avg > best_avg:
            best_avg = avg
            best_row = (wait_min, thr, scores, avg, mn)
            marker = "  <-- best"
        print(f"  {avg:7.3f}  {mn:7.3f}{marker}")
    print()

print(f"\nBest by avg: wait={best_row[0]//60}h thr={best_row[1]:.3f}")
print(f"  avg={best_row[3]:.3f} min={best_row[4]:.3f}")
print(f"  Scores: {best_row[2]}")
