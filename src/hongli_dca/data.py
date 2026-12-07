"""数据抓取与入库：中证红利行情、估值、国债收益率、信号。"""

from __future__ import annotations

import time
from datetime import date, timedelta

import akshare as ak
import numpy as np
import pandas as pd

from .config import DB_PATH, HISTORY_START, INDEX_CODE, TR_CODE
from .db import connect, init_db, query, replace_where, upsert

INDEX_COLUMNS = {
    "日期": "trade_date",
    "开盘": "open",
    "最高": "high",
    "最低": "low",
    "收盘": "close",
    "涨跌幅": "pct_chg",
    "成交量": "volume",
    "成交金额": "amount",
    "滚动市盈率": "pe_ttm",
}


def _retry(fn, attempts: int = 3, wait: float = 1.0):
    last: Exception | None = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - 第三方接口异常类型很杂
            last = exc
            if i < attempts - 1:
                time.sleep(wait * (i + 1))
    raise RuntimeError(f"接口连续 {attempts} 次失败: {last}") from last


def _to_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.date


def fetch_calendar() -> pd.DataFrame:
    df = _retry(ak.calendar_trade_date_hist_sina)
    return pd.DataFrame({"trade_date": _to_date(df["trade_date"])}).dropna()


def fetch_index_history(code: str, start: str, end: str) -> pd.DataFrame:
    raw = _retry(
        lambda: ak.index_hist_csindex(
            symbol=code, start_date=start.replace("-", ""), end_date=end.replace("-", "")
        )
    )
    df = raw.rename(columns=INDEX_COLUMNS)
    keep = ["trade_date", "open", "high", "low", "close", "pct_chg", "volume", "amount", "pe_ttm"]
    for col in keep:
        if col not in df.columns:
            df[col] = np.nan
    df = df[keep].copy()
    for col in keep[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["trade_date"] = _to_date(df["trade_date"])
    df = df.dropna(subset=["trade_date"]).drop_duplicates("trade_date", keep="last")
    df["index_code"] = code
    df["source"] = "csindex"
    return df[
        [
            "index_code",
            "trade_date",
            "open",
            "high",
            "low",
            "close",
            "pct_chg",
            "volume",
            "amount",
            "pe_ttm",
            "source",
        ]
    ].sort_values("trade_date")


def fetch_valuation() -> pd.DataFrame:
    """中证指数官网的估值快照，只有最近约 20 个交易日。"""
    raw = _retry(lambda: ak.index_value_csindex(symbol=INDEX_CODE))
    df = raw.rename(
        columns={
            "日期": "trade_date",
            "市盈率1": "pe1",
            "市盈率2": "pe2",
            "股息率1": "dy1",
            "股息率2": "dy2",
        }
    )
    keep = ["trade_date", "pe1", "pe2", "dy1", "dy2"]
    for col in keep:
        if col not in df.columns:
            df[col] = np.nan
    df = df[keep].copy()
    for col in keep[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["trade_date"] = _to_date(df["trade_date"])
    df = df.dropna(subset=["trade_date"]).drop_duplicates("trade_date", keep="last")
    df["index_code"] = INDEX_CODE
    df["source"] = "csindex"
    return df[["index_code", "trade_date", "pe1", "pe2", "dy1", "dy2", "source"]].sort_values(
        "trade_date"
    )


def fetch_cn10y(start: str) -> pd.DataFrame:
    raw = _retry(lambda: ak.bond_zh_us_yield_em(start_date=start.replace("-", "")))
    df = raw.rename(columns={"日期": "trade_date", "中国国债收益率10年": "cn10y"})
    df = df[["trade_date", "cn10y"]].copy()
    df["cn10y"] = pd.to_numeric(df["cn10y"], errors="coerce")
    df["trade_date"] = _to_date(df["trade_date"])
    df = df.dropna(subset=["trade_date"]).drop_duplicates("trade_date", keep="last")
    df["source"] = "eastmoney"
    return df[["trade_date", "cn10y", "source"]].sort_values("trade_date")


def _last_date(con, table: str, code: str | None = None) -> date | None:
    if code:
        rows = con.execute(
            f"SELECT max(trade_date) FROM {table} WHERE index_code = ?", [code]
        ).fetchall()
    else:
        rows = con.execute(f"SELECT max(trade_date) FROM {table}").fetchall()
    return rows[0][0] if rows else None


def _rolling_pct(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    arr = series.to_numpy(dtype=float)
    out = np.full(len(arr), np.nan)
    for i in range(len(arr)):
        if np.isnan(arr[i]):
            continue
        lo = max(0, i - window + 1)
        win = arr[lo : i + 1]
        win = win[~np.isnan(win)]
        if len(win) >= min_periods:
            out[i] = float((win <= arr[i]).mean())
    return pd.Series(out, index=series.index)


def build_signals(con) -> int:
    """从行情/利率表重算信号表。"""
    df = query(
        con,
        f"""
        SELECT p.trade_date,
               p.close AS price_close,
               t.close AS tr_close,
               p.pe_ttm AS pe,
               m.cn10y
        FROM index_daily p
        LEFT JOIN index_daily t
               ON t.trade_date = p.trade_date AND t.index_code = '{TR_CODE}'
        LEFT JOIN macro_yield m
               ON m.trade_date = p.trade_date
        WHERE p.index_code = '{INDEX_CODE}'
        ORDER BY p.trade_date
        """,
    )
    if df.empty:
        return 0

    df = df.sort_values("trade_date").reset_index(drop=True)
    for col in ["price_close", "tr_close", "pe", "cn10y"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    price_ret = df["price_close"].pct_change(fill_method=None)
    tr_ret = df["tr_close"].pct_change(fill_method=None)
    # 全收益与价格指数日收益之差 ≈ 当日股息回报；滚动一年求和 ≈ 隐含股息率
    dy_daily = np.log1p(tr_ret) - np.log1p(price_ret)
    df["dy_implied"] = dy_daily.rolling(252, min_periods=60).sum()
    df["dy_pct_5y"] = _rolling_pct(df["dy_implied"], 1260, 252)
    df["pe_pct_5y"] = _rolling_pct(df["pe"], 1260, 252)
    df["pe_pct_10y"] = _rolling_pct(df["pe"], 2520, 504)
    df["spread"] = df["dy_implied"] * 100 - df["cn10y"]
    df["ma250"] = df["price_close"].rolling(250, min_periods=120).mean()
    df["ma250_dev"] = df["price_close"] / df["ma250"] - 1
    df["drawdown_1y"] = df["price_close"] / df["price_close"].rolling(252, min_periods=60).max() - 1
    df["updated_at"] = pd.Timestamp.now().floor("s")

    cols = [
        "trade_date",
        "price_close",
        "tr_close",
        "pe",
        "dy_implied",
        "dy_pct_5y",
        "pe_pct_5y",
        "pe_pct_10y",
        "cn10y",
        "spread",
        "ma250",
        "ma250_dev",
        "drawdown_1y",
        "updated_at",
    ]
    return replace_where(con, "signals_daily", df[cols])


def ingest(full: bool = False, db_path=DB_PATH) -> dict[str, int]:
    con = connect(db_path)
    init_db(con)
    counts: dict[str, int] = {}
    today = date.today().isoformat()

    cal = fetch_calendar()
    counts["calendar"] = upsert(con, "trade_calendar", cal)
    calendar_set = set(cal["trade_date"])

    for code in (INDEX_CODE, TR_CODE):
        last = _last_date(con, "index_daily", code)
        start = HISTORY_START if full or last is None else (last - timedelta(days=30)).isoformat()
        hist = fetch_index_history(code, start, today)
        hist = hist[hist["trade_date"].isin(calendar_set)]
        counts[f"index_{code}"] = upsert(con, "index_daily", hist)

    val = fetch_valuation()
    counts["valuation"] = upsert(con, "index_valuation", val)

    last_yield = _last_date(con, "macro_yield")
    start = (
        HISTORY_START
        if full or last_yield is None
        else (last_yield - timedelta(days=30)).isoformat()
    )
    yields = fetch_cn10y(start)
    counts["macro_yield"] = upsert(con, "macro_yield", yields)

    counts["signals"] = build_signals(con)
    con.close()
    return counts


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="抓取中证红利数据并写入 DuckDB")
    parser.add_argument("--full", action="store_true", help="全量重拉")
    args = parser.parse_args()
    print(ingest(full=args.full))
