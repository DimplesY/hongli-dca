from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from hongli_dca.backtest import (
    Config,
    dy_multiplier,
    monthly_dates,
    pe_multiplier,
    run,
    save,
    xirr,
)


def test_xirr_one_year() -> None:
    flows = [(date(2021, 1, 1), -1000.0), (date(2022, 1, 1), 1100.0)]
    assert xirr(flows) == pytest.approx(0.10, abs=1e-4)


def test_xirr_two_contributions() -> None:
    flows = [
        (date(2021, 1, 1), -1000.0),
        (date(2022, 1, 1), -1000.0),
        (date(2023, 1, 1), 2200.0),
    ]
    rate = xirr(flows)
    assert 0.05 < rate < 0.15


def test_dividend_tiers() -> None:
    assert dy_multiplier(0.060) == 3.0
    assert dy_multiplier(0.052) == 2.0
    assert dy_multiplier(0.046) == 1.5
    assert dy_multiplier(0.040) == 1.0
    assert dy_multiplier(0.036) == 0.5
    assert dy_multiplier(0.030) == 0.0


def test_pe_tiers() -> None:
    assert pe_multiplier(6.5) == 3.0
    assert pe_multiplier(7.5) == 2.0
    assert pe_multiplier(8.0) == 1.5
    assert pe_multiplier(9.2) == 1.0
    assert pe_multiplier(11.0) == 0.5
    assert pe_multiplier(13.0) == 0.0


def test_monthly_first_trading_day() -> None:
    dates = pd.Series(pd.to_datetime(["2024-01-02", "2024-01-31", "2024-02-01", "2024-02-29"]))
    assert monthly_dates(dates, 1) == {date(2024, 1, 2), date(2024, 2, 1)}


def test_fixed_dca_engine() -> None:
    n = 24
    data = pd.DataFrame(
        {
            "trade_date": pd.date_range("2020-01-01", periods=n, freq="MS"),
            "tr_close": [1000 * 1.01**i for i in range(n)],
            "price_close": [1000 * 1.01**i for i in range(n)],
            "pe": [9.0] * n,
            "dy_implied": [0.043] * n,
            "spread": [2.5] * n,
            "ma250_dev": [0.0] * n,
            "drawdown_1y": [0.0] * n,
        }
    )
    result = run(
        Config(strategy="fixed", start="2020-01-01", end="2021-12-01", monthly=1000.0),
        data=data,
    )
    assert result.summary["n_months"] == n
    assert result.summary["total_invested"] == pytest.approx(1000.0 * n)
    assert result.summary["final_value"] > 1000.0 * n
    assert result.summary["n_buys"] == n
    assert result.summary["nav_max_drawdown"] > -0.001
    assert result.summary["time_in_market"] == pytest.approx(1.0)


def test_save_to_duckdb(tmp_path) -> None:
    data = pd.DataFrame(
        {
            "trade_date": pd.date_range("2020-01-01", periods=12, freq="MS"),
            "tr_close": [1000 + i for i in range(12)],
            "price_close": [1000 + i for i in range(12)],
            "pe": [9.0] * 12,
            "dy_implied": [0.043] * 12,
            "spread": [2.5] * 12,
            "ma250_dev": [0.0] * 12,
            "drawdown_1y": [0.0] * 12,
        }
    )
    result = run(Config(strategy="fixed", monthly=1000.0), data=data)
    db = tmp_path / "test.duckdb"
    save(result, db_path=db)
    assert db.exists()


def test_sell_stage_not_advanced_without_position() -> None:
    data = pd.DataFrame(
        {
            "trade_date": pd.date_range("2020-01-01", periods=5, freq="MS"),
            "tr_close": [1000.0] * 5,
            "price_close": [1000.0] * 5,
            "pe": [9.0] * 5,
            # 第 1 月先给卖出信号（此时还没持仓），第 3 月买入，第 5 月再卖出
            "dy_implied": [0.034, 0.040, 0.040, 0.030, 0.030],
            "spread": [2.5] * 5,
            "ma250_dev": [0.0] * 5,
            "drawdown_1y": [0.0] * 5,
        }
    )
    result = run(
        Config(strategy="valuation_dy", monthly=1000.0),
        data=data,
    )
    assert result.summary["n_sells"] == 1
