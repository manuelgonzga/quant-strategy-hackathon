"""Download only dataset02 (Feb-Apr 2021)."""
import subprocess, sys, os

folder = "data/dataset02"
os.makedirs(folder, exist_ok=True)

START = "1612137600000"  # 2021-02-01
END = "1617235200000"    # 2021-04-01

pairs = [
    ("ETH/USDT", f"{folder}/ethusdt_1m.csv"),
    ("BTC/USDT", f"{folder}/btcusdt_1m.csv"),
    ("ETH/BTC",  f"{folder}/ethbtc_1m.csv"),
]

for symbol, outpath in pairs:
    if os.path.exists(outpath):
        print(f"{outpath} exists, skipping")
        continue
    print(f"Downloading {symbol}...")
    subprocess.run([
        sys.executable, "scripts/download.py", symbol,
        "--start", START, "--end", END,
        "--output", outpath
    ])

test_csv = f"{folder}/test.csv"
print("Merging...")
subprocess.run([
    sys.executable, "scripts/merge.py",
    f"{folder}/ethusdt_1m.csv",
    f"{folder}/btcusdt_1m.csv",
    f"{folder}/ethbtc_1m.csv",
    "--output", test_csv,
    "--token1", "ETH", "--token2", "BTC", "--fiat", "USDT"
])
print(f"Done: {test_csv} ({os.path.getsize(test_csv)} bytes)")
