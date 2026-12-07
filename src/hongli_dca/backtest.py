"""定投回测引擎：信号来自 DuckDB，结果写回 DuckDB。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    DB_PATH,
    DEFAULT_ANNUAL_FEE,
    DEFAULT_BUY_FEE_BPS,
    DEFAULT_CASH_RATE,
    DEFAULT_END,
    DEFAULT_MONTHLY,
    DEFAULT_SELL_FEE_BPS,
    DEFAULT_START,
)
from .db import connect, init_db, query

STRATEGIES = (
    "fixed",
    "valuation",
    "valuation_dy",
    "valuation_pe",
    "spread",
    "ma250",
    "drawdown",
    "lump_sum",
    "wait_dy",
    "wait_pe",
)


@dataclass
class Config:
    strategy: str
    start: str = DEFAULT_START
    end: str = DEFAULT_END
    monthly: float = DEFAULT_MONTHLY
    initial_cash: float = 0.0
    annual_fee: float = DEFAULT_ANNUAL_FEE
    buy_fee_bps: float = DEFAULT_BUY_FEE_BPS
    sell_fee_bps: float = DEFAULT_SELL_FEE_BPS
    cash_rate: float = DEFAULT_CASH_RATE
    day: int = 1
    cooldown_months: int = 6
    run_name: str = "demo"


@dataclass
class State:
    sold_stage: int = 0
    bought: bool = False
    cooldown: int = 0
    mult_sum: float = 0.0
    mult_n: int = 0


@dataclass
class Result:
    summary: dict[str, Any]
    curve: pd.DataFrame
    trades: list[dict[str, Any]] = field(default_factory=list)


def _num(row: pd.Series, key: str, default: float = np.nan) -> float:
    value = row.get(key, default)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if np.isfinite(value) else default


def _tier(value: float, pairs: list[tuple[float, float]], default: float = 1.0) -> float:
    """pairs 按阈值从高到低；value >= threshold 时返回对应倍数。"""
    if not np.isfinite(value):
        return default
    for threshold, mult in pairs:
        if value >= threshold:
            return mult
    return 0.0


def dy_multiplier(dy: float) -> float:
    if not np.isfinite(dy):
        return 1.0
    return _tier(
        dy,
        [
            (0.058, 3.0),
            (0.050, 2.0),
            (0.045, 1.5),
            (0.038, 1.0),
            (0.035, 0.5),
        ],
        default=0.0,
    )


def pe_multiplier(pe: float) -> float:
    if not np.isfinite(pe):
        return 1.0
    # PE 越低越好，反向处理
    if pe <= 7.0:
        return 3.0
    if pe <= 7.8:
        return 2.0
    if pe <= 8.5:
        return 1.5
    if pe <= 10.0:
        return 1.0
    if pe <= 12.0:
        return 0.5
    return 0.0


def decide(strategy: str, row: pd.Series, state: State) -> tuple[float, float, str]:
    """返回 (买入倍数, 卖出比例, 原因)。row 是前一交易日的信号。"""
    dy = _num(row, "dy_implied")
    pe = _num(row, "pe")
    spread = _num(row, "spread")
    ma_dev = _num(row, "ma250_dev")
    dd = _num(row, "drawdown_1y")

    if strategy == "fixed":
        return 1.0, 0.0, "fixed"

    if strategy == "valuation_dy":
        mult = dy_multiplier(dy)
        sell = 0.0
        reason = f"dy={dy:.4f}"
        if dy < 0.032 and state.sold_stage < 2:
            sell, state.sold_stage = 1 / 3, 2
            reason += ",sell_stage2"
        elif dy < 0.035 and state.sold_stage < 1:
            sell, state.sold_stage = 1 / 3, 1
            reason += ",sell_stage1"
        return mult, sell, reason

    if strategy == "valuation_pe":
        mult = pe_multiplier(pe)
        sell = 0.0
        reason = f"pe={pe:.2f}"
        if pe > 14 and state.sold_stage < 2:
            sell, state.sold_stage = 0.5, 2
            reason += ",sell_pe14"
        elif pe > 12 and state.sold_stage < 1:
            sell, state.sold_stage = 1 / 3, 1
            reason += ",sell_pe12"
        return mult, sell, reason

    if strategy == "valuation":
        mult = min(dy_multiplier(dy), pe_multiplier(pe))
        reason = f"dy={dy:.4f},pe={pe:.2f}"
        sell = 0.0
        if dy < 0.032 and state.sold_stage < 2:
            sell, state.sold_stage = 1 / 3, 2
            reason += ",sell_stage2"
        elif dy < 0.035 and state.sold_stage < 1:
            sell, state.sold_stage = 1 / 3, 1
            reason += ",sell_stage1"
        elif pe > 14 and state.sold_stage < 3:
            sell, state.sold_stage = 0.5, 3
            reason += ",sell_pe"
        return mult, sell, reason

    if strategy == "spread":
        if not np.isfinite(spread):
            return 1.0, 0.0, "spread=na"
        if spread >= 3.0:
            return 2.0, 0.0, f"spread={spread:.2f}"
        if spread >= 2.0:
            return 1.0, 0.0, f"spread={spread:.2f}"
        if spread >= 1.0:
            return 0.0, 0.0, f"spread={spread:.2f}"
        sell = 0.5 if state.sold_stage < 1 else 0.0
        state.sold_stage = max(state.sold_stage, 1)
        return 0.0, sell, f"spread={spread:.2f},exit"

    if strategy == "ma250":
        if not np.isfinite(ma_dev):
            return 1.0, 0.0, "ma=na"
        if ma_dev < -0.10:
            return 3.0, 0.0, f"ma_dev={ma_dev:.3f}"
        if ma_dev < 0:
            return 2.0, 0.0, f"ma_dev={ma_dev:.3f}"
        if ma_dev > 0.15:
            return 0.5, 0.0, f"ma_dev={ma_dev:.3f}"
        return 1.0, 0.0, f"ma_dev={ma_dev:.3f}"

    if strategy == "drawdown":
        if not np.isfinite(dd):
            return 1.0, 0.0, "dd=na"
        if dd <= -0.25:
            return 3.0, 0.0, f"dd={dd:.3f}"
        if dd <= -0.15:
            return 2.0, 0.0, f"dd={dd:.3f}"
        return 1.0, 0.0, f"dd={dd:.3f}"

    return 1.0, 0.0, strategy


def monthly_dates(dates: pd.Series, day: int) -> set[date]:
    d = pd.DataFrame({"trade_date": pd.to_datetime(dates)})
    d["ym"] = d["trade_date"].dt.to_period("M")
    if day <= 1:
        picked = d.groupby("ym")["trade_date"].min()
    else:
        ge = d[d["trade_date"].dt.day >= day]
        picked = ge.groupby("ym")["trade_date"].min()
        # 该月没有 >= day 的交易日（如 2 月没有 31 日）时取月末最后一个交易日
        missing = sorted(set(d["ym"]) - set(picked.index))
        if missing:
            fallback = d[d["ym"].isin(missing)].groupby("ym")["trade_date"].max()
            picked = pd.concat([picked, fallback])
    return set(picked.dt.date)


def xirr(flows: list[tuple[date, float]]) -> float:
    if len(flows) < 2:
        return float("nan")
    d0 = min(d for d, _ in flows)
    if not any(cf < 0 for _, cf in flows) or not any(cf > 0 for _, cf in flows):
        return float("nan")

    def npv(rate: float) -> float:
        return sum(cf / (1 + rate) ** ((d - d0).days / 365.0) for d, cf in flows)

    lo, hi = -0.9999, 10.0
    f_lo, f_hi = npv(lo), npv(hi)
    if f_lo * f_hi > 0:
        return float("nan")
    for _ in range(200):
        mid = (lo + hi) / 2
        f_mid = npv(mid)
        if abs(f_mid) < 1e-9:
            return mid
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2


def load_signals(start: str, end: str, db_path=DB_PATH) -> pd.DataFrame:
    con = connect(db_path, read_only=True)
    df = query(
        con,
        f"""
        SELECT trade_date, price_close, tr_close, pe, dy_implied, dy_pct_5y,
               pe_pct_5y, pe_pct_10y, cn10y, spread, ma250, ma250_dev, drawdown_1y
        FROM signals_daily
        WHERE trade_date BETWEEN DATE '{start}' AND DATE '{end}'
          AND tr_close IS NOT NULL
        ORDER BY trade_date
        """,
    )
    con.close()
    if df.empty:
        raise SystemExit(f"{start} ~ {end} 没有信号数据，请先运行 ingest")
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df.reset_index(drop=True)


def run(cfg: Config, data: pd.DataFrame | None = None) -> Result:
    if data is None:
        data = load_signals(cfg.start, cfg.end)
    data = data.sort_values("trade_date").reset_index(drop=True)
    if len(data) < 2:
        raise SystemExit("数据太少")

    dates = data["trade_date"]
    sched = monthly_dates(dates, cfg.day)
    n_months = len(sched)
    is_lump = cfg.strategy in {"lump_sum", "wait_dy", "wait_pe"}
    initial = cfg.initial_cash
    if is_lump and initial <= 0:
        initial = cfg.monthly * n_months

    buy_fee = cfg.buy_fee_bps / 10_000
    sell_fee = cfg.sell_fee_bps / 10_000
    daily_fee = (1 - cfg.annual_fee) ** (1 / 252) - 1
    daily_cash = (1 + cfg.cash_rate) ** (1 / 252) - 1

    pos_units = 0.0
    total_bought = 0.0
    total_sold = 0.0
    days_in_market = 0
    cash = 0.0
    nav_units = 0.0
    nav = 1.0
    invested = 0.0
    fee_factor = 1.0
    peak_nav = 1.0
    max_dd = 0.0
    peak_account = 0.0
    max_dd_account = 0.0
    flows: list[tuple[date, float]] = []
    curve: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    state = State()

    for i, row in data.iterrows():
        d = row["trade_date"].date()
        # 用全收益指数作为可交易价格：分红自动再投，避免另建分红现金流
        price = float(row["tr_close"])
        prev = data.iloc[i - 1] if i > 0 else row

        if is_lump:
            if i == 0 and initial > 0:
                if nav_units == 0:
                    nav = 1.0
                nav_units += initial / nav
                cash += initial
                invested += initial
                flows.append((d, -initial))
                trades.append(
                    {
                        "trade_date": d,
                        "action": "contribute",
                        "amount": initial,
                        "price": price,
                        "units": initial / nav,
                        "reason": "initial",
                    }
                )
            if not state.bought:
                trigger = True
                if cfg.strategy == "wait_dy":
                    trigger = _num(prev, "dy_implied", -1) >= 0.05
                elif cfg.strategy == "wait_pe":
                    pe = _num(prev, "pe", np.inf)
                    trigger = pe <= 7.0
                if trigger or i == len(data) - 1:
                    if cash > 0:
                        spend = cash
                        units = spend / (price * (1 + buy_fee))
                        pos_units += units
                        total_bought += spend
                        cash = 0.0
                        state.bought = True
                        trades.append(
                            {
                                "trade_date": d,
                                "action": "buy",
                                "amount": spend,
                                "price": price,
                                "units": units,
                                "reason": "lump" if trigger else "lump_forced_end",
                            }
                        )
        elif d in sched:
            # 只在每月扣款日做决策，避免把“月度倍数”执行成每日买入
            if state.cooldown > 0:
                state.cooldown -= 1
            stage_before = state.sold_stage
            mult, sell_frac, reason = decide(cfg.strategy, prev, state)
            # 没有持仓时不要推进止盈阶段，否则第一次真正持仓后会被“提前止盈”卡住
            if pos_units <= 0 or sell_frac <= 0:
                state.sold_stage = stage_before

            # 当月外部投入 = 基数 × 倍数（倍数 0 表示当月不投）
            if mult > 0:
                contribution = cfg.monthly * mult
                if nav_units == 0:
                    nav = 1.0
                nav_units += contribution / nav
                cash += contribution
                invested += contribution
                flows.append((d, -contribution))
                state.mult_sum += mult
                state.mult_n += 1
                trades.append(
                    {
                        "trade_date": d,
                        "action": "contribute",
                        "amount": contribution,
                        "price": price,
                        "units": contribution / nav,
                        "reason": f"{reason},mult={mult:g}",
                    }
                )

            # 卖出
            if sell_frac > 0 and pos_units > 0:
                qty = pos_units * sell_frac
                proceeds = qty * price * (1 - sell_fee)
                pos_units -= qty
                total_sold += proceeds
                cash += proceeds
                state.cooldown = cfg.cooldown_months
                trades.append(
                    {
                        "trade_date": d,
                        "action": "sell",
                        "amount": proceeds,
                        "price": price,
                        "units": qty,
                        "reason": reason,
                    }
                )

            # 买入：当月投入 + 账上现金（如止盈回款）一起买入
            if mult > 0 and cash > 0 and state.cooldown == 0:
                spend = cash
                units = spend / (price * (1 + buy_fee))
                pos_units += units
                total_bought += spend
                cash = 0.0
                trades.append(
                    {
                        "trade_date": d,
                        "action": "buy",
                        "amount": spend,
                        "price": price,
                        "units": units,
                        "reason": reason,
                    }
                )

        # 5) 每日费用与现金利息（空仓时不收基金管理费）
        if pos_units == 0:
            fee_factor = 1.0
        fee_factor *= 1 + daily_fee
        cash *= 1 + daily_cash
        position = pos_units * price * fee_factor
        if position > 0:
            days_in_market += 1
        account = position + cash
        if nav_units > 0:
            nav = account / nav_units
        peak_nav = max(peak_nav, nav)
        max_dd = min(max_dd, nav / peak_nav - 1)
        peak_account = max(peak_account, account)
        if peak_account > 0:
            max_dd_account = min(max_dd_account, account / peak_account - 1)
        curve.append(
            {
                "trade_date": d,
                "nav": nav,
                "account_value": account,
                "invested": invested,
                "cash": cash,
                "position_value": position,
            }
        )

    final = curve[-1]["account_value"]
    flows.append((curve[-1]["trade_date"], final))
    n_buys = sum(1 for t in trades if t["action"] == "buy")
    n_sells = sum(1 for t in trades if t["action"] == "sell")
    avg_mult = state.mult_sum / state.mult_n if state.mult_n else float("nan")
    summary = {
        "run_name": cfg.run_name,
        "strategy": cfg.strategy,
        "start_date": curve[0]["trade_date"],
        "end_date": curve[-1]["trade_date"],
        "monthly_amount": cfg.monthly,
        "initial_cash": initial,
        "total_invested": invested,
        "final_value": final,
        "profit": final - invested,
        "simple_return": final / invested - 1 if invested else float("nan"),
        "xirr": xirr(flows),
        "nav_max_drawdown": max_dd,
        "n_buys": n_buys,
        "n_sells": n_sells,
        "avg_multiplier": avg_mult,
        "n_months": n_months,
        "total_bought": total_bought,
        "total_sold": total_sold,
        "deploy_ratio": invested / (cfg.monthly * n_months) if n_months else float("nan"),
        "final_cash_pct": curve[-1]["cash"] / final if final else float("nan"),
        "time_in_market": days_in_market / len(data),
        "account_max_drawdown": max_dd_account,
        "params_json": json.dumps(
            {
                "day": cfg.day,
                "annual_fee": cfg.annual_fee,
                "buy_fee_bps": cfg.buy_fee_bps,
                "sell_fee_bps": cfg.sell_fee_bps,
                "cash_rate": cfg.cash_rate,
                "cooldown_months": cfg.cooldown_months,
            },
            ensure_ascii=False,
        ),
        "created_at": pd.Timestamp.now().floor("s"),
    }
    curve_df = pd.DataFrame(curve)
    curve_df["run_name"] = cfg.run_name
    curve_df["strategy"] = cfg.strategy
    return Result(summary=summary, curve=curve_df, trades=trades)


def save(result: Result, db_path=DB_PATH) -> None:
    con = connect(db_path)
    init_db(con)
    s = result.summary
    con.execute(
        "DELETE FROM backtest_summary WHERE run_name = ? AND strategy = ?",
        [s["run_name"], s["strategy"]],
    )
    con.execute(
        "DELETE FROM backtest_curve WHERE run_name = ? AND strategy = ?",
        [s["run_name"], s["strategy"]],
    )
    con.execute(
        "DELETE FROM backtest_trades WHERE run_name = ? AND strategy = ?",
        [s["run_name"], s["strategy"]],
    )
    summary_df = pd.DataFrame([s])
    con.register("_summary", summary_df)
    con.execute("INSERT INTO backtest_summary BY NAME SELECT * FROM _summary")
    con.unregister("_summary")

    curve = result.curve[
        [
            "run_name",
            "strategy",
            "trade_date",
            "nav",
            "account_value",
            "invested",
            "cash",
            "position_value",
        ]
    ]
    con.register("_curve", curve)
    con.execute("INSERT INTO backtest_curve BY NAME SELECT * FROM _curve")
    con.unregister("_curve")

    if result.trades:
        trades = pd.DataFrame(result.trades)
        trades["run_name"] = s["run_name"]
        trades["strategy"] = s["strategy"]
        trades = trades[
            ["run_name", "strategy", "trade_date", "action", "amount", "price", "units", "reason"]
        ]
        con.register("_trades", trades)
        con.execute("INSERT INTO backtest_trades BY NAME SELECT * FROM _trades")
        con.unregister("_trades")
    con.close()


def run_all(cfg: Config, strategies: tuple[str, ...] = STRATEGIES) -> list[Result]:
    data = load_signals(cfg.start, cfg.end)
    results = []
    for strategy in strategies:
        c = Config(**{**cfg.__dict__, "strategy": strategy})
        results.append(run(c, data))
    return results


if __name__ == "__main__":
    from .cli import main

    main()
