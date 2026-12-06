"""_signal_mask: the SAR leg must fire only on a fresh flip to UP.

Regression for the pandas-3 bug: `~sar_up.shift(1).fillna(False)` kept the
shifted Series object-dtype, `~` turned each bool into -1/-2, and every bar with
SAR below price counted as a flip (live: 21 alerts vs 15 correct, May-Dec 2026).
"""
import pandas as pd

from tools.capitulation_watch import _signal_mask


def _frame(sar_below_from: int, n: int = 60) -> pd.DataFrame:
    """48h drop of 20% into the last bar; MACD hist crosses >0 on the last bar.
    SAR sits below price from bar `sar_below_from` on (above before it)."""
    close = [100.0] * (n - 1) + [80.0]
    sar = [c + 5.0 if i < sar_below_from else c - 5.0 for i, c in enumerate(close)]
    mhist = [-1.0] * (n - 1) + [1.0]
    idx = pd.date_range("2026-12-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"close": close, "sar": sar, "mhist": mhist}, index=idx)


def test_fresh_sar_flip_fires():
    df = _frame(sar_below_from=58)          # flipped up 2 bars ago (inside 3)
    assert bool(_signal_mask(df).iloc[-1])


def test_stale_sar_uptrend_does_not_fire():
    df = _frame(sar_below_from=10)          # below price for 50 bars, no recent flip
    assert not bool(_signal_mask(df).iloc[-1])


def test_mask_is_bool_dtype():
    assert _signal_mask(_frame(sar_below_from=58)).dtype == bool
