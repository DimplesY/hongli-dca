"""命令行入口。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date

import pandas as pd
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from .backtest import STRATEGIES, Config, State, decide, run, run_all, save
from .config import (
    DEFAULT_ANNUAL_FEE,
    DEFAULT_BUY_FEE_BPS,
    DEFAULT_CASH_RATE,
    DEFAULT_END,
    DEFAULT_MONTHLY,
    DEFAULT_SELL_FEE_BPS,
    DEFAULT_START,
)
from .data import ingest
from .db import connect, init_db, query


def _add_backtest_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--strategy", default="all", choices=("all", *STRATEGIES))
    p.add_argument("--start", default=DEFAULT_START)
    p.add_argument("--end", default=DEFAULT_END)
    p.add_argument(
        "--monthly",
        type=float,
        default=DEFAULT_MONTHLY,
        help=f"每月定投金额（默认 {DEFAULT_MONTHLY:.0f} 元）",
    )
    p.add_argument(
        "--initial",
        type=float,
        default=0.0,
        help="初始资金；lump/wait 策略为 0 时自动按总计划投入",
    )
    p.add_argument("--annual-fee", type=float, default=DEFAULT_ANNUAL_FEE)
    p.add_argument("--buy-fee-bps", type=float, default=DEFAULT_BUY_FEE_BPS)
    p.add_argument("--sell-fee-bps", type=float, default=DEFAULT_SELL_FEE_BPS)
    p.add_argument("--cash-rate", type=float, default=DEFAULT_CASH_RATE)
    p.add_argument("--day", type=int, default=1, help="每月扣款日；1 表示每月第一个交易日")
    p.add_argument("--cooldown-months", type=int, default=6)
    p.add_argument("--run-name", default="demo")
    p.add_argument("--no-save", action="store_true")


console = Console()

MONTHLY_STRATEGIES = tuple(
    s for s in STRATEGIES if s not in {"lump_sum", "wait_dy", "wait_pe"}
)


def _pct(value: float) -> str:
    return "-" if pd.isna(value) else f"{value:.2%}"


def _money(value: float) -> str:
    if pd.isna(value):
        return "-"
    if abs(value) >= 1e8:
        return f"{value / 1e8:.2f}亿"
    if abs(value) >= 1e4:
        return f"{value / 1e4:.1f}万"
    return f"{value:,.0f}"


def _xirr_style(value: float) -> str:
    if pd.isna(value):
        return "dim"
    if value >= 0.08:
        return "bold green"
    if value >= 0.05:
        return "yellow"
    return "red"


def _drawdown_style(value: float) -> str:
    if pd.isna(value):
        return "dim"
    if value <= -0.40:
        return "red"
    if value <= -0.20:
        return "yellow"
    return "green"


def _latest_signal() -> pd.Series | None:
    try:
        con = connect(read_only=True)
        df = query(
            con,
            """
            SELECT dy_implied, pe, spread, ma250_dev, drawdown_1y
            FROM signals_daily
            ORDER BY trade_date DESC
            LIMIT 1
            """,
        )
        con.close()
    except Exception:  # noqa: BLE001 - 报表阶段不应因缺库中断
        return None
    return None if df.empty else df.iloc[0]


def _scheduled_in_month(dates: list[date], day: int) -> date | None:
    if not dates:
        return None
    dates = sorted(dates)
    if day > 1:
        late = [d for d in dates if d.day >= day]
        return late[0] if late else dates[-1]
    return dates[0]


def _calendar_dates(start: date, end: date) -> list[date]:
    try:
        con = connect(read_only=True)
        rows = con.execute(
            """
            SELECT trade_date FROM trade_calendar
            WHERE trade_date BETWEEN ? AND ?
            ORDER BY trade_date
            """,
            [start, end],
        ).fetchall()
        con.close()
    except Exception:  # noqa: BLE001
        return []
    return [row[0] for row in rows]


def _weekday_dates(start: date, end: date) -> list[date]:
    """日历未覆盖时的兜底：工作日，剔除元旦/五一/国庆固定假期。"""
    fixed_holidays = {
        (1, 1),
        (5, 1),
        (5, 2),
        (5, 3),
        (10, 1),
        (10, 2),
        (10, 3),
    }
    return [
        d.date()
        for d in pd.bdate_range(start, end)
        if (d.month, d.day) not in fixed_holidays
    ]


def _next_dca_date(day: int, month: str | None = None) -> date | None:
    """下一次满足扣款日的交易日；指定 month（YYYY-MM）则取该月。"""
    if month:
        start = pd.Timestamp(f"{month}-01").date()
        end = (pd.Timestamp(start) + pd.offsets.MonthEnd(1)).date()
        dates = _calendar_dates(start, end) or _weekday_dates(start, end)
        return _scheduled_in_month(dates, day)

    today = date.today()
    month_start = pd.Timestamp(today).to_period("M").start_time.date()
    next_start = (pd.Timestamp(today).to_period("M") + 1).start_time.date()
    end = (pd.Timestamp(next_start) + pd.offsets.MonthEnd(1)).date()

    dates = _calendar_dates(month_start, end)
    fallback = _weekday_dates(month_start, end)
    dates = dates or fallback

    current = [
        d for d in dates if d.year == month_start.year and d.month == month_start.month
    ] or [d for d in fallback if d.year == month_start.year and d.month == month_start.month]
    following = [
        d for d in dates if d.year == next_start.year and d.month == next_start.month
    ] or [d for d in fallback if d.year == next_start.year and d.month == next_start.month]
    scheduled = _scheduled_in_month(current, day)
    if scheduled and scheduled >= today:
        return scheduled
    return _scheduled_in_month(following, day)


def build_guidance(df: pd.DataFrame, month: str | None = None) -> dict[str, dict]:
    if df.empty:
        return {}
    latest = _latest_signal()
    if latest is None:
        return {}

    day = 1
    try:
        params = json.loads(df.iloc[0].get("params_json") or "{}")
        day = int(params.get("day", 1))
    except (TypeError, ValueError, json.JSONDecodeError):
        pass
    next_date = _next_dca_date(day, month=month)

    guidance: dict[str, dict] = {}
    for _, row in df.iterrows():
        strategy = str(row["strategy"])
        monthly = float(row.get("monthly_amount") or 0)
        if strategy == "lump_sum":
            guidance[strategy] = {"date": None, "amount": None, "note": "已建仓"}
        elif strategy == "wait_dy":
            note = "已建仓" if float(latest.get("dy_implied") or 0) >= 0.05 else "等股息率≥5%"
            guidance[strategy] = {"date": None, "amount": None, "note": note}
        elif strategy == "wait_pe":
            note = "已建仓" if float(latest.get("pe") or 99) <= 7 else "等 PE≤7"
            guidance[strategy] = {"date": None, "amount": None, "note": note}
        else:
            mult, _, reason = decide(strategy, latest, State())
            guidance[strategy] = {
                "date": next_date,
                "amount": monthly * mult,
                "mult": mult,
                "note": reason,
            }
    return guidance


def _next_dca_cell(guidance: dict) -> Text:
    if guidance.get("amount") is None:
        return Text(f"—\n{guidance.get('note', '待计算')}", style="dim")
    d = guidance.get("date")
    date_text = d.strftime("%Y-%m-%d") if d else "—"
    amount = float(guidance["amount"])
    if amount > 0:
        return Text(f"{date_text}\n{amount:,.0f} 元", style="bold green")
    return Text(f"{date_text}\n暂停", style="dim red")


def build_summary_table(df: pd.DataFrame, guidance: dict[str, dict] | None = None) -> Table:
    guidance = guidance or {}
    table = Table(
        title="中证红利定投回测汇总",
        box=box.SIMPLE,
        header_style="bold cyan",
        title_style="bold",
        title_justify="left",
        caption="金额万/亿；下行=基准；回撤上=账户/下=净值；下次按最新信号",
        caption_style="dim",
        caption_justify="left",
        pad_edge=False,
        show_lines=False,
    )
    table.add_column("策略", style="bold", no_wrap=True)
    table.add_column("总投入", justify="right")
    table.add_column("期末市值", justify="right")
    table.add_column("年化", justify="right")
    table.add_column("回撤", justify="right")
    table.add_column("下次定投", justify="right")

    for _, row in df.iterrows():
        total = Text(_money(row["total_invested"]))
        total.append(f"\n基准 {_pct(row['deploy_ratio'])}", style="dim")

        drawdown = Text(
            _pct(row["account_max_drawdown"]),
            style=_drawdown_style(row["account_max_drawdown"]),
        )
        drawdown.append(f"\n净值 {_pct(row['nav_max_drawdown'])}", style="dim")

        table.add_row(
            str(row["strategy"]),
            total,
            _money(row["final_value"]),
            Text(_pct(row["xirr"]), style=_xirr_style(row["xirr"])),
            drawdown,
            _next_dca_cell(guidance.get(str(row["strategy"]), {})),
        )
    return table


def _print_summary(df: pd.DataFrame) -> None:
    console.print(build_summary_table(df, build_guidance(df)))


def _print_guide(monthly: float, day: int, month: str | None = None) -> None:
    df = pd.DataFrame(
        [
            {
                "strategy": strategy,
                "monthly_amount": monthly,
                "params_json": json.dumps({"day": day}),
            }
            for strategy in MONTHLY_STRATEGIES
        ]
    )
    guidance = build_guidance(df, month=month)
    if not guidance:
        console.print("[yellow]没有可用信号，请先运行：uv run python -m hongli_dca ingest[/yellow]")
        return

    table = Table(
        title="下次定投指引（按月）",
        box=box.SIMPLE,
        header_style="bold cyan",
        title_style="bold",
        title_justify="left",
        caption="金额 = 月投金额 × 倍数；依据为最新信号；日期以交易日历为准",
        caption_style="dim",
        caption_justify="left",
        pad_edge=False,
    )
    table.add_column("策略", style="bold", no_wrap=True)
    table.add_column("定投日", justify="right")
    table.add_column("金额", justify="right")
    table.add_column("倍数", justify="right")
    table.add_column("依据")

    for strategy in MONTHLY_STRATEGIES:
        g = guidance.get(strategy, {})
        d = g.get("date")
        date_text = d.strftime("%Y-%m-%d") if d else "—"
        amount = g.get("amount")
        if amount is None:
            amount_text, style = "—", "dim"
        elif amount > 0:
            amount_text, style = f"{amount:,.0f} 元", "bold green"
        else:
            amount_text, style = "暂停", "dim red"
        mult = g.get("mult")
        table.add_row(
            strategy,
            date_text,
            Text(amount_text, style=style),
            f"{mult:g}x" if mult is not None else "—",
            g.get("note", ""),
        )
    console.print(table)


def _print_counts(counts: dict[str, int]) -> None:
    labels = {
        "calendar": "交易日历",
        "index_000922": "中证红利行情",
        "index_H00922": "全收益指数",
        "valuation": "估值快照",
        "macro_yield": "10Y 国债",
        "signals": "回测信号",
    }
    table = Table(
        title="数据抓取结果",
        box=box.SIMPLE,
        header_style="bold cyan",
        title_style="bold",
        title_justify="left",
        pad_edge=False,
    )
    table.add_column("数据表")
    table.add_column("写入行数", justify="right")
    for key, value in counts.items():
        table.add_row(labels.get(key, key), f"{value:,}")
    console.print(table)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="hongli-dca", description="中证红利定投研究与回测")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="初始化 DuckDB 表")

    p_ingest = sub.add_parser("ingest", help="抓取行情/估值/利率并重算信号")
    p_ingest.add_argument("--full", action="store_true")

    p_guide = sub.add_parser("guide", help="按最新信号给出下一次定投指引")
    p_guide.add_argument(
        "--monthly",
        type=float,
        default=DEFAULT_MONTHLY,
        help=f"每月定投金额（默认 {DEFAULT_MONTHLY:.0f} 元）",
    )
    p_guide.add_argument("--day", type=int, default=1, help="每月扣款日；1 表示每月第一个交易日")
    p_guide.add_argument("--month", default=None, help="指定月份 YYYY-MM；默认取下一次扣款日")

    p_bt = sub.add_parser("backtest", help="跑定投回测")
    _add_backtest_args(p_bt)

    p_report = sub.add_parser("report", help="查看已保存的回测结果")
    p_report.add_argument("--run-name", default="demo")

    args = parser.parse_args(argv)

    if args.cmd == "init":
        con = connect()
        init_db(con)
        con.close()
        console.print("[green]DuckDB 表已初始化[/green]")
        return

    if args.cmd == "ingest":
        _print_counts(ingest(full=args.full))
        return

    if args.cmd == "guide":
        if not 1 <= args.day <= 31:
            parser.error("--day 应在 1-31 之间")
        if args.month:
            try:
                pd.Timestamp(f"{args.month}-01")
            except ValueError:
                parser.error("--month 格式应为 YYYY-MM")
        _print_guide(args.monthly, args.day, args.month)
        return

    if args.cmd == "backtest":
        cfg = Config(
            strategy=args.strategy,
            start=args.start,
            end=args.end,
            monthly=args.monthly,
            initial_cash=args.initial,
            annual_fee=args.annual_fee,
            buy_fee_bps=args.buy_fee_bps,
            sell_fee_bps=args.sell_fee_bps,
            cash_rate=args.cash_rate,
            day=args.day,
            cooldown_months=args.cooldown_months,
            run_name=args.run_name,
        )
        if args.strategy == "all":
            results = run_all(cfg)
        else:
            results = [run(cfg)]
        if not args.no_save:
            for result in results:
                save(result)
        _print_summary(pd.DataFrame([r.summary for r in results]))
        return

    if args.cmd == "report":
        con = connect(read_only=True)
        df = query(
            con,
            f"""
            SELECT * FROM backtest_summary
            WHERE run_name = '{args.run_name}'
            ORDER BY xirr DESC NULLS LAST
            """,
        )
        con.close()
        if df.empty:
            console.print(f"[yellow]没有 run_name={args.run_name} 的结果[/yellow]")
            return
        _print_summary(df)
        return


def guide_main() -> None:
    """控制台入口：hongli-guide 等价于 hongli-dca guide。"""
    main(["guide", *sys.argv[1:]])


if __name__ == "__main__":
    main()
