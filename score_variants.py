"""
Direct targeted scoring of key strategy variants on all datasets.
Runs each one sequentially to avoid subprocess hangs.
"""
import json, os, sys, tarfile

DATASETS = [
    ("ds03_comp", "data/test.csv"),
    ("ds01_bear", "data/dataset01/test.csv"),
    ("ds02_bull", "data/dataset02/test.csv"),
]

# --- Strategy code templates ---
SWAP_HOLD = '''class Strategy:
    def __init__(self):
        self.swapped = False
        self.bought = False
    def on_data(self, md, bal):
        p2 = float(md.get("token_2/fiat", {}).get("close", 0))
        cx = float(md.get("token_1/token_2", {}).get("close", 0))
        fee = float(md.get("token_2/fiat", {}).get("fee", 0.0003))
        if p2 <= 0:
            return None
        if not self.swapped and cx > 0 and bal["token_1"] > 1e-10:
            self.swapped = True
            return [{"pair": "token_1/token_2", "side": "sell", "qty": bal["token_1"]}]
        if not self.bought and bal["fiat"] > 100:
            self.bought = True
            qty = (bal["fiat"] * 0.99) / (p2 * (1 + fee))
            return [{"pair": "token_2/fiat", "side": "buy", "qty": qty}]
        return None
'''

def buyonly_code(wait, thr):
    return f'''class Strategy:
    OBSERVE_MIN = {wait}
    BUY_THRESHOLD = {thr}
    def __init__(self):
        self.step = 0
        self.first_p2 = None
        self.decided = False
        self.do_buy = False
        self.swapped_eth = False
        self.bought_btc = False
    def on_data(self, md, bal):
        self.step += 1
        p2 = float(md.get("token_2/fiat", {{}}).get("close", 0))
        cx = float(md.get("token_1/token_2", {{}}).get("close", 0))
        fee = float(md.get("token_2/fiat", {{}}).get("fee", 0.0003))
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
            if not self.swapped_eth and cx > 0 and bal["token_1"] > 1e-10:
                self.swapped_eth = True
                return [{{"pair": "token_1/token_2", "side": "sell", "qty": bal["token_1"]}}]
            if not self.bought_btc and bal["fiat"] > 100:
                self.bought_btc = True
                qty = (bal["fiat"] * 0.99) / (p2 * (1 + fee))
                return [{{"pair": "token_2/fiat", "side": "buy", "qty": qty}}]
        return None
'''

HOLD = '''class Strategy:
    def __init__(self):
        pass
    def on_data(self, md, bal):
        return None
'''

def score_one(code, data_path, sub_path):
    """Write strategy, build, trade, score — all in-process."""
    with open("strategy/strategy.py", "w") as f:
        f.write(code)
    with tarfile.open("alpha_submission.tgz", "w:gz") as t:
        t.add("strategy")
    
    # Run trade
    import subprocess
    r = subprocess.run([
        sys.executable, "-m", "exchange.trade", "alpha_submission.tgz",
        "--data", data_path, "--output", sub_path,
        "--token1_balance", "100", "--token2_balance", "10",
        "--fiat_balance", "500000", "--fee", "3"
    ], capture_output=True, text=True, timeout=120)
    
    if r.returncode != 0:
        return None
    
    # Score
    r2 = subprocess.run([
        sys.executable, "score.py",
        "--data", data_path, "--trades", sub_path,
        "--fiat", "500000", "--token1", "100", "--token2", "10", "--fee_bps", "3"
    ], capture_output=True, text=True, timeout=120)
    
    try:
        return json.loads(r2.stdout)["score"]
    except:
        return None

# --- Variants to test ---
variants = {
    "hold":             HOLD,
    "swap_hold":        SWAP_HOLD,
    "buyonly_36h_-0.07": buyonly_code(2160, -0.07),
    "buyonly_36h_-0.05": buyonly_code(2160, -0.05),
    "buyonly_48h_-0.07": buyonly_code(2880, -0.07),
    "buyonly_48h_-0.05": buyonly_code(2880, -0.05),
    "buyonly_48h_-0.01": buyonly_code(2880, -0.01),
    "buyonly_72h_-0.05": buyonly_code(4320, -0.05),
    "buyonly_72h_-0.01": buyonly_code(4320, -0.01),
}

print(f"{'Variant':<25}", end="")
for l, _ in DATASETS:
    print(f"  {l:>10}", end="")
print(f"  {'AVG':>7}  {'MIN':>7}")
print("=" * 80)

for vname, vcode in variants.items():
    scores = {}
    for label, data_path in DATASETS:
        sub = data_path.replace("test.csv", "sub_tmp.csv")
        sc = score_one(vcode, data_path, sub)
        scores[label] = sc
        if os.path.exists(sub):
            os.remove(sub)
    
    vals = [v for v in scores.values() if v is not None]
    avg = sum(vals) / len(vals) if vals else -999
    mn = min(vals) if vals else -999
    
    print(f"  {vname:<23}", end="")
    for l, _ in DATASETS:
        v = scores.get(l)
        print(f"  {v:>10.3f}" if v is not None else "       ERR", end="")
    print(f"  {avg:7.3f}  {mn:7.3f}")
