"""
Focused test of three-tier strategy variants on 3 real datasets.
Avoids running download scripts by directly using existing data.
"""
import subprocess, sys, json, os, tarfile

DATASETS = [
    ("ds03_comp", "data/test.csv"),
    ("ds01_bear", "data/dataset01/test.csv"),
    ("ds02_bull", "data/dataset02/test.csv"),
]

TEMPLATE_THREETIER = '''class Strategy:
    OBSERVE_MIN = {wait}
    BUY_THRESHOLD = {buy_thr}
    SELL_THRESHOLD = {sell_thr}

    def __init__(self):
        self.step = 0
        self.first_p2 = None
        self.decided = False
        self.action = None
        self.swapped_eth = False
        self.bought_btc = False
        self.sold_all = False

    def on_data(self, market_data, balances):
        self.step += 1
        p2 = float(market_data.get("token_2/fiat", {{}}).get("close", 0))
        cx = float(market_data.get("token_1/token_2", {{}}).get("close", 0))
        fee = float(market_data.get("token_2/fiat", {{}}).get("fee", 0.0003))

        if p2 <= 0:
            return None
        if self.first_p2 is None:
            self.first_p2 = p2

        if self.sold_all:
            return None
        if self.action == "buy" and self.swapped_eth and self.bought_btc:
            return None
        if self.decided and self.action is None:
            return None

        if not self.decided and self.step >= self.OBSERVE_MIN:
            self.decided = True
            mom = (p2 - self.first_p2) / self.first_p2
            if mom >= self.BUY_THRESHOLD:
                self.action = "buy"
            elif mom <= self.SELL_THRESHOLD:
                self.action = "sell"
            else:
                self.action = None  # hold

        if not self.decided:
            return None

        if self.action == "buy":
            if not self.swapped_eth and cx > 0 and balances["token_1"] > 1e-10:
                self.swapped_eth = True
                return [{{"pair": "token_1/token_2", "side": "sell", "qty": balances["token_1"]}}]
            if not self.bought_btc and balances["fiat"] > 100:
                self.bought_btc = True
                qty = (balances["fiat"] * 0.99) / (p2 * (1 + fee))
                return [{{"pair": "token_2/fiat", "side": "buy", "qty": qty}}]

        elif self.action == "sell":
            orders = []
            if balances["token_2"] > 1e-10:
                orders.append({{"pair": "token_2/fiat", "side": "sell", "qty": balances["token_2"]}})
            if balances["token_1"] > 1e-10:
                orders.append({{"pair": "token_1/fiat", "side": "sell", "qty": balances["token_1"]}})
            self.sold_all = True
            return orders if orders else None

        return None
'''

TEMPLATE_BUYONLY = '''class Strategy:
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

def run_variant(code, datasets):
    with open("strategy/strategy.py", "w") as f:
        f.write(code)
    with tarfile.open("alpha_submission.tgz", "w:gz") as t:
        t.add("strategy")
    
    scores = {}
    for label, data_path in datasets:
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
            result = json.loads(r2.stdout)
            scores[label] = result["score"]
        except:
            scores[label] = None
        
        if os.path.exists(sub_csv):
            os.remove(sub_csv)
    return scores


# ---- Define variants ----
variants = {}

# BuyOnly baselines
for wait in [2160, 2880, 4320]:
    for thr in [-0.07, -0.05, -0.03, -0.01, 0.0]:
        label = f"buyonly_{wait//60}h_t{thr}"
        variants[label] = TEMPLATE_BUYONLY.format(wait=wait, thr=thr)

# Three-tier: the key combos
for wait in [2160, 2880, 4320]:
    for buy_thr, sell_thr in [
        (-0.01, -0.02), (-0.01, -0.03), (-0.01, -0.04),
        (0.0, -0.02), (0.0, -0.03), (0.0, -0.04),
        (-0.02, -0.03), (-0.02, -0.04), (-0.02, -0.05),
        (-0.03, -0.05), (-0.03, -0.07),
        (-0.05, -0.07), (-0.05, -0.10),
        (-0.07, -0.10),
    ]:
        label = f"3t_{wait//60}h_b{buy_thr}_s{sell_thr}"
        variants[label] = TEMPLATE_THREETIER.format(wait=wait, buy_thr=buy_thr, sell_thr=sell_thr)

print(f"Testing {len(variants)} variants on {len(DATASETS)} datasets\n")

# ---- Run ----
print(f"{'Variant':<35} ", end="")
for l, _ in DATASETS:
    print(f"  {l:>10}", end="")
print(f"  {'AVG':>7}  {'MIN':>7}")
print("=" * 95)

results = []
for label, code in sorted(variants.items()):
    scores = run_variant(code, DATASETS)
    vals = [v for v in scores.values() if v is not None]
    avg = sum(vals) / len(vals) if vals else -999
    mn = min(vals) if vals else -999
    
    print(f"  {label:<33} ", end="")
    for l, _ in DATASETS:
        v = scores.get(l)
        print(f"  {v:>10.3f}" if v is not None else "       ERR", end="")
    print(f"  {avg:7.3f}  {mn:7.3f}")
    
    results.append((label, scores, avg, mn))

# ---- Rankings ----
print("\n--- Best by AVG ---")
results.sort(key=lambda r: -r[2])
for r in results[:10]:
    print(f"  {r[0]:<35} avg={r[2]:7.3f} min={r[3]:7.3f} {r[1]}")

print("\n--- Best by WORST CASE (min) ---")
results.sort(key=lambda r: -r[3])
for r in results[:10]:
    print(f"  {r[0]:<35} avg={r[2]:7.3f} min={r[3]:7.3f} {r[1]}")
