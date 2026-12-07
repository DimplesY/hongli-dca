from __future__ import annotations

from datetime import date

import pandas as pd
from rich.console import Console

from hongli_dca.cli import MONTHLY_STRATEGIES, build_summary_table


def _summary_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "strategy": "fixed",
                "n_months": 204,
                "total_invested": 612_000.0,
                "final_value": 1_320_762.0,
                "xirr": 0.0849,
                "nav_max_drawdown": -0.4570,
                "account_max_drawdown": -0.4264,
                "deploy_ratio": 1.0,
                "final_cash_pct": 0.0,
                "time_in_market": 1.0,
                "n_buys": 204,
                "n_sells": 0,
            }
        ]
    )


def test_summary_table_headers_are_chinese() -> None:
    table = build_summary_table(_summary_df())
    headers = [getattr(column.header, "plain", str(column.header)) for column in table.columns]
    assert headers == ["策略", "总投入", "期末市值", "年化", "回撤", "下次定投"]
    assert table.row_count == 1


def test_summary_table_fits_80_columns() -> None:
    console = Console(record=True, width=80, force_terminal=False)
    console.print(build_summary_table(_summary_df()))
    text = console.export_text(styles=False)
    assert "策略" in text
    assert "61.2万" in text
    assert "8.49%" in text
    assert "…" not in text


def test_next_dca_column() -> None:
    guidance = {
        "fixed": {"date": date(2027, 1, 4), "amount": 2000.0, "note": "fixed"}
    }
    console = Console(record=True, width=80, force_terminal=False)
    console.print(build_summary_table(_summary_df(), guidance))
    text = console.export_text(styles=False)
    assert "2027-01-04" in text
    assert "2,000" in text
    assert "元" in text


def test_scheduled_in_month() -> None:
    from hongli_dca.cli import _scheduled_in_month

    days = [date(2026, 12, 1), date(2026, 12, 10), date(2026, 12, 31)]
    assert _scheduled_in_month(days, 1) == date(2026, 12, 1)
    assert _scheduled_in_month(days, 10) == date(2026, 12, 10)
    assert _scheduled_in_month(days, 31) == date(2026, 12, 31)


def test_monthly_strategies_exclude_lump_and_wait() -> None:
    assert "fixed" in MONTHLY_STRATEGIES
    assert "ma250" in MONTHLY_STRATEGIES
    assert "lump_sum" not in MONTHLY_STRATEGIES
    assert "wait_dy" not in MONTHLY_STRATEGIES
    assert "wait_pe" not in MONTHLY_STRATEGIES
