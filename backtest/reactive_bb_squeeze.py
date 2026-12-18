"""Reactive-loop task: the BB squeeze + ADX strategy on BTC 6h bars, walk-forward.

Each step backtests one 60-day window with the settings the policy proposed before that window was seen. The last
20 percent of the data never appears in a run step. After the run, the final programs walk on through it with no
decisions (HOLDOUT_STEPS), and validate() scores the last settings held fixed over all of it. The agent sees neither.
The strategy is the BBSqueezeADX class from bb_squeeze_adx.py, loaded on its own (that script's backtest and
optimize calls do not run), so this file adds no trading rules. One small difference: during warmup the strategy's
squeeze-release flag still updates and an entry it would take there is dropped, so a window's first trade can differ
from a continuous run. Backtest only: nothing here can place an order.

The harness is scripts/reactive_loop.py in the reactive-loop skill (qunewsguy16/conway_skills, reactive-loop/).
From backtest/, with H set to that scripts folder:
  python3 $H/reactive_loop.py check reactive_bb_squeeze.py
  python3 $H/reactive_loop.py baseline reactive_bb_squeeze.py --out reactive_runs/base.json
  python3 $H/reactive_loop.py run reactive_bb_squeeze.py --backend mailbox --decisions 8
  python3 $H/reactive_loop.py compare reactive_runs/base.json reactive_runs/<run>
"""
import ast
import math
from pathlib import Path

import pandas as pd
from backtesting import Backtest

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "BTC-6h-1000wks-data.csv"
WINDOW, WARMUP, HOLDOUT = 240, 120, 0.2  # bars: 60 days per step, 30 days of indicator warmup, last 20% held out
CASH, COMMISSION = 100_000, 0.002


def _strategy_class():
    """BBSqueezeADX from bb_squeeze_adx.py: its imports and the class, nothing else from that script."""
    path = HERE / "bb_squeeze_adx.py"
    tree = ast.parse(path.read_text())
    keep = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
            or (isinstance(n, ast.ClassDef) and n.name == "BBSqueezeADX")]
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)
    return ns["BBSqueezeADX"]


BBSqueezeADX = _strategy_class()


class WindowedBBSqueezeADX(BBSqueezeADX):
    """The same strategy, opening no trades before bar trade_from (the indicator warmup)."""
    trade_from = 0

    def buy(self, **kw):
        if len(self.data) > self.trade_from:
            return super().buy(**kw)

    def sell(self, **kw):
        if len(self.data) > self.trade_from:
            return super().sell(**kw)


_df = pd.read_csv(DATA, parse_dates=["datetime"], index_col="datetime")
_df.columns = ["Open", "High", "Low", "Close", "Volume"]
HOLD_START = int(len(_df) * (1 - HOLDOUT))

NAMES = ["bb_window", "bb_std", "keltner_window", "keltner_atr_mult", "adx_period", "adx_threshold",
         "take_profit", "stop_loss"]
KNOBS = {
    "bb_window": {"type": "int", "min": 5, "max": 60},
    "bb_std": {"type": "float", "min": 1.0, "max": 3.5},
    "keltner_window": {"type": "int", "min": 5, "max": 60},
    "keltner_atr_mult": {"type": "float", "min": 0.5, "max": 3.0},
    "adx_period": {"type": "int", "min": 5, "max": 40},
    "adx_threshold": {"type": "float", "min": 10.0, "max": 50.0},
    "take_profit": {"type": "float", "min": 0.005, "max": 0.3},
    "stop_loss": {"type": "float", "min": 0.005, "max": 0.2},
}
BASELINE = {k: getattr(BBSqueezeADX, k) for k in NAMES}

GOAL = ("EXAMPLE, confirm or replace before an agent run: BBSqueezeADX on BTC 6h bars with its settings adapted "
        "window by window; judged by the return and max drawdown of the final policy on the held-out last 20 "
        "percent of the data, against the class defaults")
FACTS = (f"Each step is one {WINDOW}-bar (60-day) window of BTC 6h bars, in time order from {_df.index[0]:%Y-%m}; "
         f"the policy proposes settings before the window is seen. Cash {CASH}, commission {COMMISSION}. obs "
         "holds the window's buy-and-hold return (the market regime), trades, drawdown and win rate.")
TOTAL_STEPS = (HOLD_START - WARMUP) // WINDOW
HOLDOUT_STEPS = (len(_df) - HOLD_START) // WINDOW
REDO_SAFE = True


def _clean(x):
    x = float(x)
    return None if math.isnan(x) else round(x, 4)


def _backtest(frame, params):
    stats = Backtest(frame, WindowedBBSqueezeADX, cash=CASH, commission=COMMISSION,
                     finalize_trades=True).run(**params, trade_from=WARMUP)
    return {"score": _clean(stats["Return [%]"]), "buy_hold_pct": _clean(stats["Buy & Hold Return [%]"]),
            "max_drawdown_pct": _clean(stats["Max. Drawdown [%]"]), "trades": int(stats["# Trades"]),
            "win_rate_pct": _clean(stats["Win Rate [%]"]), "sharpe": _clean(stats["Sharpe Ratio"])}


def run_step(step, params):
    if step <= TOTAL_STEPS:
        start = (step - 1) * WINDOW  # warmup bars, then the window
    else:  # held-out steps, run only after the agent's run is over
        start = HOLD_START + (step - TOTAL_STEPS - 1) * WINDOW - WARMUP
    frame = _df.iloc[start:start + WARMUP + WINDOW]
    obs = _backtest(frame, params)
    obs["window_start"] = f"{frame.index[WARMUP]:%Y-%m-%d}"
    return obs


def validate(params):
    """The last settings held fixed over the whole held-out 20 percent, warmup taken from just before it."""
    return _backtest(_df.iloc[HOLD_START - WARMUP:], params)


def GUARD(obs, params):
    """A new policy on trial is put back if one window draws down more than 25 percent."""
    dd = obs.get("max_drawdown_pct")
    return f"window drawdown {dd}% beyond -25%" if dd is not None and dd < -25 else None
