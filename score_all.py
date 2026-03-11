"""
Score the current strategy on all available datasets.
"""
import subprocess, sys, json

DATASETS = [
    ("dataset03 (Feb-Apr 2025, competition)", "data/test.csv"),
    ("dataset01 (Feb-Apr 2025, wider)",       "data/dataset01/test.csv"),
    ("dataset02 (Feb-Apr 2021, bull)",         "data/dataset02/test.csv"),
]

for label, data_path in DATASETS:
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"  Data: {data_path}")
    print(f"{'='*60}")
    
    # Run trade
    sub_csv = data_path.replace("test.csv", "submission.csv")
    r = subprocess.run([
        sys.executable, "-m", "exchange.trade", "alpha_submission.tgz",
        "--data", data_path,
        "--output", sub_csv,
        "--token1_balance", "100",
        "--token2_balance", "10",
        "--fiat_balance", "500000",
        "--fee", "3"
    ], capture_output=True, text=True)
    
    if r.returncode != 0:
        print(f"  TRADE ERROR: {r.stderr}")
        continue
    
    # Score
    r2 = subprocess.run([
        sys.executable, "score.py",
        "--data", data_path,
        "--trades", sub_csv,
        "--fiat", "500000",
        "--token1", "100",
        "--token2", "10",
        "--fee_bps", "3"
    ], capture_output=True, text=True)
    
    if r2.returncode != 0:
        print(f"  SCORE ERROR: {r2.stderr}")
        continue
    
    try:
        result = json.loads(r2.stdout)
        sc = result["score"]
        sharpe = result["trading"]["sharpe"]
        mdd = result["trading"]["max_drawdown"]
        turnover = result["trading"]["turnover"]
        trades = result["trading"]["trade_count"]
        pnl_pct = result["pnl"]["percentage"]
        
        print(f"  SCORE:    {sc:.3f}")
        print(f"  Sharpe:   {sharpe:.4f}")
        print(f"  MaxDD:    {mdd:.4f}")
        print(f"  Turnover: ${turnover:,.0f}")
        print(f"  Trades:   {trades}")
        print(f"  PnL:      {pnl_pct:.2f}%")
    except Exception as e:
        print(f"  Parse error: {e}")
        print(f"  Raw: {r2.stdout[:500]}")
