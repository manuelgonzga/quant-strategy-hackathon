"""
Download and prepare multiple test datasets from Binance.
Each dataset gets its own folder under data/ with a test.csv ready for scoring.
"""
import subprocess
import sys
import os

DATASETS = {
    "dataset01": {
        "start": "1738368000000",   # 2025-02-01
        "end":   "1743465600000",   # 2025-04-01
        "desc":  "Feb-Apr 2025 (overlaps with competition period)"
    },
    "dataset02": {
        "start": "1612137600000",   # 2021-02-01
        "end":   "1617235200000",   # 2021-04-01
        "desc":  "Feb-Apr 2021 (BTC $33K->$59K, strong bull)"
    },
}

TOKEN1 = "ETH"
TOKEN2 = "BTC"
FIAT = "USDT"

def download_dataset(name, start_ts, end_ts, desc):
    folder = os.path.join("data", name)
    os.makedirs(folder, exist_ok=True)
    
    test_csv = os.path.join(folder, "test.csv")
    if os.path.exists(test_csv):
        print(f"\n=== {name}: {desc} — ALREADY EXISTS, skipping ===\n")
        return True
    
    print(f"\n{'='*60}")
    print(f"Downloading {name}: {desc}")
    print(f"Period: {start_ts} -> {end_ts}")
    print(f"{'='*60}\n")
    
    pairs = [
        (f"{TOKEN1}/{FIAT}", f"{TOKEN1.lower()}{FIAT.lower()}_1m.csv"),
        (f"{TOKEN2}/{FIAT}", f"{TOKEN2.lower()}{FIAT.lower()}_1m.csv"),
        (f"{TOKEN1}/{TOKEN2}", f"{TOKEN1.lower()}{TOKEN2.lower()}_1m.csv"),
    ]
    
    csv_files = []
    for symbol, filename in pairs:
        outpath = os.path.join(folder, filename)
        csv_files.append(outpath)
        if os.path.exists(outpath):
            print(f"  {filename} already exists, skipping download")
            continue
        print(f"  Downloading {symbol}...")
        result = subprocess.run([
            sys.executable, "scripts/download.py", symbol,
            "--start", start_ts, "--end", end_ts,
            "--output", outpath
        ], capture_output=False)
        if result.returncode != 0:
            print(f"  ERROR downloading {symbol}")
            return False
    
    # Merge
    print(f"  Merging into {test_csv}...")
    result = subprocess.run([
        sys.executable, "scripts/merge.py",
        csv_files[0], csv_files[1], csv_files[2],
        "--output", test_csv,
        "--token1", TOKEN1,
        "--token2", TOKEN2,
        "--fiat", FIAT,
    ], capture_output=False)
    
    if result.returncode != 0:
        print(f"  ERROR merging files")
        return False
    
    print(f"  OK: {test_csv} ready")
    return True


if __name__ == "__main__":
    for name, info in DATASETS.items():
        ok = download_dataset(name, info["start"], info["end"], info["desc"])
        if not ok:
            print(f"Failed on {name}, continuing...")
    
    print("\n\nDone! Datasets available:")
    for name, info in DATASETS.items():
        test_csv = os.path.join("data", name, "test.csv")
        exists = "OK" if os.path.exists(test_csv) else "MISSING"
        print(f"  {name}: {info['desc']} [{exists}]")
    print(f"  dataset03: Feb-Apr 2025 competition data [OK - data/test.csv]")
