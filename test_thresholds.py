"""
Test different BuyOnly thresholds on all 3 real datasets.
"""
import subprocess, sys, json, os, tarfile, shutil

DATASETS = [
    ("ds03_comp", "data/test.csv"),
    ("ds01_bear", "data/dataset01/test.csv"),
    ("ds02_bull", "data/dataset02/test.csv"),
]

# Test thresholds from very permissive to very strict
THRESHOLDS = [
    -0.10, -0.07, -0.05, -0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02
]
WAITS = [2160, 2880, 4320]  # 36h, 48h, 72h in minutes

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

def score_variant(wait, thr, datasets):
    # Write strategy
    code = TEMPLATE.format(wait=wait, thr=thr)
    with open("strategy/strategy.py", "w") as f:
        f.write(code)
    
    # Build tarball
    with tarfile.open("alpha_submission.tgz", "w:gz") as t:
        t.add("strategy")
    
    scores = {}
    for label, data_path in datasets:
        sub_csv = data_path.replace("test.csv", f"sub_tmp.csv")
        r = subprocess.run([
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
            result = json.loads(r2.stdout)
            scores[label] = result["score"]
        except:
            scores[label] = None
        
        if os.path.exists(sub_csv):
            os.remove(sub_csv)
    
    return scores


# Header
print(f"{'Wait':>6} {'Thr':>7}  ", end="")
for label, _ in DATASETS:
    print(f"  {label:>10}", end="")
print(f"  {'AVG':>7}  {'MIN':>7}")
print("=" * 80)

best = None
best_min = -999

for wait in WAITS:
    for thr in THRESHOLDS:
        scores = score_variant(wait, thr, DATASETS)
        vals = [scores.get(l) for l, _ in DATASETS]
        vals_clean = [v for v in vals if v is not None]
        avg = sum(vals_clean) / len(vals_clean) if vals_clean else -999
        mn = min(vals_clean) if vals_clean else -999
        
        print(f"  {wait//60:>4}h {thr:>7.3f}  ", end="")
        for l, _ in DATASETS:
            v = scores.get(l)
            print(f"  {v:>10.3f}" if v is not None else f"  {'ERR':>10}", end="")
        print(f"  {avg:>7.3f}  {mn:>7.3f}", end="")
        
        # Track best by min-score (worst case)
        if mn > best_min:
            best_min = mn
            best = (wait, thr, scores, avg, mn)
            print("  <-- best min", end="")
        print()
    print()

if best:
    w, t, sc, avg, mn = best
    print(f"\nBest worst-case: wait={w//60}h thr={t:.3f} avg={avg:.3f} min={mn:.3f}")
    print(f"  Scores: {sc}")
