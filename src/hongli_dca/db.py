"""DuckDB 连接与表结构。"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS index_daily (
    index_code  VARCHAR NOT NULL,
    trade_date  DATE    NOT NULL,
    open        DOUBLE,
    high        DOUBLE,
    low         DOUBLE,
    close       DOUBLE,
    pct_chg     DOUBLE,
    volume      DOUBLE,
    amount      DOUBLE,
    pe_ttm      DOUBLE,
    source      VARCHAR,
    PRIMARY KEY (index_code, trade_date)
);

CREATE TABLE IF NOT EXISTS index_valuation (
    index_code  VARCHAR NOT NULL,
    trade_date  DATE    NOT NULL,
    pe1         DOUBLE,
    pe2         DOUBLE,
    dy1         DOUBLE,
    dy2         DOUBLE,
    source      VARCHAR,
    PRIMARY KEY (index_code, trade_date)
);

CREATE TABLE IF NOT EXISTS macro_yield (
    trade_date  DATE PRIMARY KEY,
    cn10y       DOUBLE,
    source      VARCHAR
);

CREATE TABLE IF NOT EXISTS trade_calendar (
    trade_date  DATE PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS signals_daily (
    trade_date    DATE PRIMARY KEY,
    price_close   DOUBLE,
    tr_close      DOUBLE,
    pe            DOUBLE,
    dy_implied    DOUBLE,
    dy_pct_5y     DOUBLE,
    pe_pct_5y     DOUBLE,
    pe_pct_10y    DOUBLE,
    cn10y         DOUBLE,
    spread        DOUBLE,
    ma250         DOUBLE,
    ma250_dev     DOUBLE,
    drawdown_1y   DOUBLE,
    updated_at    TIMESTAMP
);

CREATE TABLE IF NOT EXISTS backtest_summary (
    run_name          VARCHAR NOT NULL,
    strategy          VARCHAR NOT NULL,
    start_date        DATE,
    end_date          DATE,
    monthly_amount    DOUBLE,
    initial_cash      DOUBLE,
    total_invested    DOUBLE,
    final_value       DOUBLE,
    profit            DOUBLE,
    simple_return     DOUBLE,
    xirr              DOUBLE,
    nav_max_drawdown  DOUBLE,
    n_buys            INTEGER,
    n_sells           INTEGER,
    avg_multiplier    DOUBLE,
    n_months          INTEGER,
    total_bought      DOUBLE,
    total_sold        DOUBLE,
    deploy_ratio      DOUBLE,
    final_cash_pct    DOUBLE,
    time_in_market    DOUBLE,
    account_max_drawdown DOUBLE,
    params_json       VARCHAR,
    created_at        TIMESTAMP,
    PRIMARY KEY (run_name, strategy)
);

CREATE TABLE IF NOT EXISTS backtest_curve (
    run_name        VARCHAR NOT NULL,
    strategy        VARCHAR NOT NULL,
    trade_date      DATE    NOT NULL,
    nav             DOUBLE,
    account_value   DOUBLE,
    invested        DOUBLE,
    cash            DOUBLE,
    position_value  DOUBLE,
    PRIMARY KEY (run_name, strategy, trade_date)
);

CREATE TABLE IF NOT EXISTS backtest_trades (
    run_name    VARCHAR,
    strategy    VARCHAR,
    trade_date  DATE,
    action      VARCHAR,
    amount      DOUBLE,
    price       DOUBLE,
    units       DOUBLE,
    reason      VARCHAR
);
"""


def connect(path: str | Path = DB_PATH, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path), read_only=read_only)


def init_db(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(SCHEMA)
    # 兼容旧库：给 backtest_summary 补新增列
    existing = {row[1] for row in con.execute("PRAGMA table_info(backtest_summary)").fetchall()}
    for name, typ in {
        "n_months": "INTEGER",
        "total_bought": "DOUBLE",
        "total_sold": "DOUBLE",
        "deploy_ratio": "DOUBLE",
        "final_cash_pct": "DOUBLE",
        "time_in_market": "DOUBLE",
        "account_max_drawdown": "DOUBLE",
    }.items():
        if name not in existing:
            con.execute(f"ALTER TABLE backtest_summary ADD COLUMN {name} {typ}")
    con.commit()


def upsert(con: duckdb.DuckDBPyConnection, table: str, df: pd.DataFrame) -> int:
    """按表的主键 upsert。空 DataFrame 直接返回 0。"""
    if df.empty:
        return 0
    con.register("_upsert_df", df)
    try:
        con.execute(f"INSERT OR REPLACE INTO {table} BY NAME SELECT * FROM _upsert_df")
    finally:
        con.unregister("_upsert_df")
    return len(df)


def replace_where(
    con: duckdb.DuckDBPyConnection,
    table: str,
    df: pd.DataFrame,
    date_col: str = "trade_date",
    start: str | None = None,
    end: str | None = None,
) -> int:
    """删除日期区间后整段写入，适合信号表这类可重算数据。"""
    if df.empty:
        return 0
    clauses = []
    if start:
        clauses.append(f"{date_col} >= DATE '{start}'")
    if end:
        clauses.append(f"{date_col} <= DATE '{end}'")
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    con.execute(f"DELETE FROM {table}{where}")
    return upsert(con, table, df)


def query(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    return con.execute(sql).fetch_df()
