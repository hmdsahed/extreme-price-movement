"""Convert Binance public 1-minute kline zips (data.binance.vision) into one parquet per symbol.

Usage: python -I src/prepare_binance.py RAW_DIR OUT_DIR
Columns produced match what pipeline/step2 expect: system_time, midpoint (=close), buys, sells,
plus high/low for range-based volatility features.
"""
import sys
import zipfile
from pathlib import Path

import pandas as pd

COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
        "trades", "taker_buy_base", "taker_buy_quote", "ignore"]


def read_zip(p: Path) -> pd.DataFrame:
    with zipfile.ZipFile(p) as z:
        with z.open(z.namelist()[0]) as f:
            df = pd.read_csv(f, header=None)
    if not str(df.iloc[0, 0]).isdigit():  # some files have a header row
        df = df.iloc[1:]
    df.columns = COLS
    return df


def main(raw, out):
    raw, out = Path(raw), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    syms = sorted({p.name.split("-")[0] for p in raw.glob("*.zip")})
    for s in syms:
        df = pd.concat([read_zip(p) for p in sorted(raw.glob(f"{s}-1m-*.zip"))])
        t = df["open_time"].astype("int64")
        unit = "us" if t.max() > 1e14 else "ms"
        o = pd.DataFrame({
            "system_time": pd.to_datetime(t, unit=unit),
            "midpoint": df["close"].astype(float),
            "high": df["high"].astype(float),
            "low": df["low"].astype(float),
            "buys": df["taker_buy_quote"].astype(float),
            "sells": df["quote_volume"].astype(float) - df["taker_buy_quote"].astype(float),
        }).drop_duplicates("system_time").sort_values("system_time")
        # reindex to a full minute grid so rolling windows mean minutes; forward-fill price gaps
        o = o.set_index("system_time").asfreq("1min")
        gaps = int(o["midpoint"].isna().sum())
        o["midpoint"] = o["midpoint"].ffill()
        o[["high", "low"]] = o[["high", "low"]].ffill()
        o[["buys", "sells"]] = o[["buys", "sells"]].fillna(0.0)
        o = o.reset_index()
        o.to_parquet(out / f"{s}_1m.parquet", index=False)
        print(s, len(o), o.system_time.min(), o.system_time.max(), "filled gaps:", gaps)


if __name__ == "__main__":
    main(*sys.argv[1:3])
