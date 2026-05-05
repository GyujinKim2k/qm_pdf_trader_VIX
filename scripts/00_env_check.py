import sys
from pathlib import Path
import numpy as np
import pandas as pd


def maybe(import_name: str):
    try:
        mod = __import__(import_name)
        return getattr(mod, "__version__", "?")
    except ImportError as e:
        return f"MISSING ({e})"


print("=== Environment Check ===")
print(f"Python:  {sys.version.split()[0]}")
print(f"NumPy:   {np.__version__}")
print(f"Pandas:  {pd.__version__}")
print(f"PyArrow: {maybe('pyarrow')}")
print(f"SciPy:   {maybe('scipy')}")
print(f"Torch:   {maybe('torch')}")
print(f"yfinance:{maybe('yfinance')}")
print(f"requests:{maybe('requests')}")

try:
    import torch
    print(f"CUDA:    available={torch.cuda.is_available()}, "
          f"devices={torch.cuda.device_count()}")
except Exception:
    pass

RAW_KIBOT = Path("data/raw/kibot/IVE")
RAW_VIX = Path("data/raw/yfinance")
PROC = Path("data/processed")

print("\n=== Path Check ===")
print(f"Kibot IVE raw   : exists={RAW_KIBOT.exists()}  → {RAW_KIBOT}")
print(f"yfinance VIX raw: exists={RAW_VIX.exists()}    → {RAW_VIX}")
print(f"Processed root  : exists={PROC.exists()}       → {PROC}")

if RAW_KIBOT.exists():
    yrs = sorted([p.name for p in RAW_KIBOT.iterdir() if p.is_dir()])
    print(f"  IVE years: {yrs[0] if yrs else '(none)'} … {yrs[-1] if yrs else '(none)'} "
          f"({len(yrs)} years)")

if PROC.exists():
    sub = sorted([p.name for p in PROC.iterdir() if p.is_dir()])
    print(f"  processed subdirs: {sub}")

print("\n=== Sample parquet round-trip ===")
try:
    sample = RAW_KIBOT / "2024" / "bars_1m.parquet"
    if sample.exists():
        df = pd.read_parquet(sample)
        print(f"  read {sample.name}: {len(df):,} rows, cols={list(df.columns)}")
    else:
        print(f"  (skip — {sample} not present yet)")
except Exception as e:
    print(f"  FAILED: {e}")

print("\nEnvironment check complete.")
