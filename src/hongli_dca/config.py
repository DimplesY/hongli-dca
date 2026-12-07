"""项目配置：路径、标的、默认参数。"""

from __future__ import annotations

import os
from pathlib import Path

# src/hongli_dca/config.py -> 仓库根目录
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DB_PATH = Path(os.environ.get("HONGLI_DCA_DB", DATA_DIR / "hongli.duckdb"))

# 中证红利价格指数 / 全收益指数
INDEX_CODE = "000922"
TR_CODE = "H00922"

# 指数基日
HISTORY_START = "2004-12-31"

# 默认回测参数
DEFAULT_START = "2010-01-01"
DEFAULT_END = "2026-12-04"
DEFAULT_MONTHLY = 2000.0
DEFAULT_ANNUAL_FEE = 0.002  # 0.20% 管理+托管
DEFAULT_BUY_FEE_BPS = 2.0  # 0.02% 佣金
DEFAULT_SELL_FEE_BPS = 2.0
DEFAULT_CASH_RATE = 0.015  # 未投入现金年化 1.5%
