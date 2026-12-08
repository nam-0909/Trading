import hashlib
import hmac
import math
from decimal import Decimal
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import pytest

from coinbot.analysis.labels import forward_z, triple_barrier, zigzag, swings
from coinbot.backtest.engine import BTConfig, _simulate_exit, metrics, run_portfolio
from coinbot.data.archive import parse_klines
from coinbot.data.store import resample
from coinbot.data.universe import filter_usdt_symbols, looks_like_stablecoin
from coinbot.exchange.binance_futures import BinanceFutures, SymbolRules, qty_for_notional
from coinbot.exchange.brokers import PaperBroker
from coinbot.features import indicators as ta
from coinbot.features.build import bar_features, bar_features_chunked, _asof_join, gap_mask


def make_bars(n=3000, seed=0, freq="1h", start="2022-01-03"):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.01, n)
    close = 100 * np.exp(np.cumsum(r))
    open_ = np.r_[100, close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.005, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.005, n))
    vol = rng.uniform(10, 100, n)
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC", name="time")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol,
                         "quote_volume": vol * close, "trades": rng.integers(10, 100, n),
                         "taker_buy_base": vol * 0.5, "taker_buy_quote": vol * close * 0.5}, index=idx)


def test_features_have_no_lookahead():
    bars = make_bars(1500)
    full = bar_features(bars)
    for cut in (600, 900, 1499):
        part = bar_features(bars.iloc[: cut + 1])
        a = full.iloc[cut]
        b = part.iloc[-1]
        both = a.notna() & b.notna()
        assert (a.notna() == b.notna()).all(), "NaN pattern differs"
        np.testing.assert_allclose(a[both].astype(float), b[both].astype(float), rtol=1e-6, atol=1e-9)


def test_chunked_features_match_full():
    import coinbot.features.build as fb
    bars = make_bars(9000)
    full = bar_features(bars)
    old = fb.CHUNK, fb.OVERLAP
    fb.CHUNK, fb.OVERLAP = 3000, 2500
    try:
        ch = bar_features_chunked(bars)
    finally:
        fb.CHUNK, fb.OVERLAP = old
    cols = ["rsi14", "macd_hist_n", "bb_pctb", "adx", "dist_ema50", "vol_z20"]
    np.testing.assert_allclose(ch[cols].iloc[3500:].astype(float), full[cols].iloc[3500:].astype(float),
                               rtol=1e-3, atol=1e-4)


def test_rsi_bounds_and_known_value():
    up = pd.Series(np.arange(1, 50, dtype=float))
    assert ta.rsi(up, 14).dropna().iloc[-1] == pytest.approx(100.0)
    bars = make_bars(500)
    r = ta.rsi(bars.close).dropna()
    assert r.between(0, 100).all()


def test_resample_matches_binance_weekly_and_monthly():
    bars = make_bars(24 * 70, start="2024-01-01")  # 2024-01-01 is a Monday
    w = resample(bars, "1w")
    assert (w.index.dayofweek == 0).all()
    first_week = bars.loc["2024-01-01":"2024-01-07"]
    assert w.iloc[0].open == first_week.open.iloc[0]
    assert w.iloc[0].high == first_week.high.max()
    assert w.iloc[0].close == first_week.close.iloc[-1]
    assert w.iloc[0].volume == pytest.approx(first_week.volume.sum())
    m = resample(bars, "1M")
    assert m.index[0] == pd.Timestamp("2024-01-01", tz="UTC")
    assert m.index[-1] == pd.Timestamp("2024-02-01", tz="UTC")  # partial March dropped
    d = resample(bars, "1d")
    assert len(d) == 70


def test_asof_join_uses_only_closed_higher_tf_bars():
    hourly = pd.date_range("2024-01-01", periods=48, freq="1h", tz="UTC")
    close_h = hourly + pd.Timedelta(hours=1)
    daily = pd.DataFrame({"x": [1.0, 2.0]}, index=pd.date_range("2024-01-01", periods=2, freq="1D", tz="UTC"))
    j = _asof_join(close_h, daily, daily.index + pd.Timedelta(days=1), "d_")
    # hourly bars closing before 2024-01-02 00:00 must not see day 1's value
    assert j["d_x"].iloc[:23].isna().all()
    assert j["d_x"].iloc[23] == 1.0      # the 23:00 bar closes at midnight with the daily bar
    assert j["d_x"].iloc[47] == 2.0


def test_triple_barrier_and_forward_z():
    idx = pd.date_range("2024-01-01", periods=6, freq="1h", tz="UTC")
    df = pd.DataFrame({"close": [100, 100, 100, 100, 100, 100.0],
                       "high": [100, 101, 103, 100, 100, 100.0],
                       "low": [100, 99.5, 99, 100, 100, 100.0]}, index=idx)
    natr = pd.Series(0.01, index=idx)
    lab, bars = triple_barrier(df, natr, 2.0, 2.0, 3)
    assert lab.iloc[0] == 1 and bars.iloc[0] == 2           # +2% reached on the 2nd bar
    assert np.isnan(lab.iloc[-1])                            # no future
    df2 = df.copy()
    df2.loc[idx[1], ["high", "low"]] = [103, 97]             # both barriers inside one bar
    assert triple_barrier(df2, natr, 2.0, 2.0, 3)[0].iloc[0] == 0
    fz = forward_z(df.close, natr, 2)
    assert fz.iloc[0] == 0 and np.isnan(fz.iloc[-1])


def test_zigzag_finds_swings():
    up = np.linspace(100, 200, 50)
    down = np.linspace(200, 120, 40)
    c = np.r_[up, down, np.linspace(120, 180, 30)]
    idx = pd.date_range("2024-01-01", periods=len(c), freq="1D", tz="UTC")
    df = pd.DataFrame({"open": c, "high": c * 1.001, "low": c * 0.999, "close": c}, index=idx)
    atr = pd.Series(2.0, index=idx)
    piv = zigzag(df, atr, k=5)
    assert list(piv.type[:3]) == [-1, 1, -1]          # start low, top near 200, bottom near 120
    assert abs(piv.price.iloc[1] - 200.2) < 1 and abs(piv.price.iloc[2] - 119.9) < 1
    legs = swings(df, piv)
    assert legs.dir.iloc[0] == 1 and legs.move.iloc[0] > 0.9
    assert legs.dir.iloc[1] == -1 and legs.move.iloc[1] < -0.35


def test_exit_simulation_stop_first_and_gaps():
    o = np.array([100, 100, 100, 95.0])
    h = np.array([100, 103, 100, 96.0])
    l = np.array([100, 97, 100, 94.0])
    c = np.array([100, 100, 100, 95.0])
    # both TP 102 and SL 98 inside bar 1 -> stop assumed first
    j, px, reason = _simulate_exit(o, h, l, c, 0, 1, 102.0, 98.0, 5)
    assert (j, px, reason) == (1, 98.0, -1)
    # gap through the stop: filled at the open, not at the stop
    j, px, reason = _simulate_exit(o, h, np.array([100, 99, 99, 94.0]), c, 0, 1, 110.0, 96.0, 5)
    assert (j, px, reason) == (3, 95.0, -1)
    # short take-profit
    j, px, reason = _simulate_exit(o, h, l, c, 0, -1, 98.0, 110.0, 5)
    assert reason == 1 and px == 98.0
    # time exit
    j, px, reason = _simulate_exit(np.full(4, 100.0), np.full(4, 100.5), np.full(4, 99.5), np.full(4, 100.0),
                                   0, 1, 105.0, 95.0, 2)
    assert (j, reason) == (2, 0)
    # a hole in the data (delisting/relaunch) closes the trade before it, never across it
    gap = np.array([False, True, False, False])
    j, px, reason = _simulate_exit(o, np.full(4, 100.5), np.full(4, 99.5), np.array([100, 99, 5000, 5000.0]),
                                   0, -1, 90.0, 110.0, 5, gap)
    assert (j, px, reason) == (1, 99.0, 2)


def test_portfolio_limits_and_compounding():
    t = pd.Timestamp("2024-01-01", tz="UTC")
    trades = pd.DataFrame({
        "symbol": ["A", "B", "A", "C"],
        "entry_time": [t, t, t + pd.Timedelta(hours=1), t + pd.Timedelta(hours=1)],
        "exit_time": [t + pd.Timedelta(hours=5)] * 4,
        "dir": [1, -1, 1, 1], "edge": [0.3, 0.2, 0.5, 0.1], "natr": [0.01] * 4,
        "gross": [0.02, -0.01, 0.0, 0.0], "ret": [0.02, -0.01, 0.0, 0.0], "reason": [1, -1, 0, 0]})
    cfg = BTConfig(max_positions=2, risk_per_trade=0.01, k_sl=2.0, max_pos_leverage=1.0)
    tk, curve = run_portfolio(trades, cfg)
    assert list(tk.symbol) == ["A", "B"]          # A already held, max 2 positions -> C skipped
    assert tk.notional.iloc[0] == pytest.approx(5000.0)  # 1% risk / 2% stop distance = 0.5x equity
    assert curve.iloc[-1] == pytest.approx(10_000 + 5000 * 0.02 + 5000 * -0.01)
    m = metrics(tk, curve, 10_000)
    assert m["trades"] == 2 and m["win_rate"] == 0.5


def test_paper_broker_pnl_and_fees():
    b = PaperBroker(cash=1000, fee=0.001, slippage=0.0)
    b.set_price("X", 100)
    f = b.open("X", 1, 500, math.log(1.02), math.log(1 / 0.98))
    assert f.tp == pytest.approx(102) and f.sl == pytest.approx(98)
    b.set_price("X", 110)
    assert b.equity() == pytest.approx(1000 - 0.5 + 50)
    b.close("X")
    assert b.cash == pytest.approx(1000 - 0.5 + 50 - 0.55)
    b.set_price("Y", 50)
    b.open("Y", -1, 100, 0.02, 0.02)
    b.set_price("Y", 40)
    b.close("Y")
    assert b.cash == pytest.approx(1000 - 0.5 + 50 - 0.55 - 0.1 + 20 - 0.08)


def test_binance_signature_and_rounding():
    c = BinanceFutures("key", "secret", mode="testnet")
    qs = urlencode({"symbol": "BTCUSDT", "timestamp": 1})
    assert hmac.new(b"secret", qs.encode(), hashlib.sha256).hexdigest() == \
        hmac.new(c.secret, qs.encode(), hashlib.sha256).hexdigest()
    r = SymbolRules("BTCUSDT", Decimal("0.001"), Decimal("0.001"), Decimal("0.1"), 100.0)
    assert r.round_qty(0.12345) == Decimal("0.123")
    assert r.round_price(47123.456) == Decimal("47123.5")
    assert qty_for_notional(r, 50, 50_000) == 0          # below min notional
    assert qty_for_notional(r, 500, 50_000) == Decimal("0.01")


def test_universe_filter():
    syms = ["BTCUSDT", "BTCUPUSDT", "BTCDOWNUSDT", "JUPUSDT", "USDCUSDT", "ETHUSDT", "ETHBULLUSDT", "BTCBUSD"]
    assert filter_usdt_symbols(syms) == ["BTCUSDT", "JUPUSDT", "ETHUSDT"]
    assert looks_like_stablecoin(pd.Series(np.full(100, 1.0005)))
    assert not looks_like_stablecoin(pd.Series(np.linspace(1, 3, 100)))


def test_parse_klines_microseconds_and_header():
    raw = (b"open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,"
           b"taker_buy_quote_volume,ignore\n"
           b"1735689600000000,1,2,0.5,1.5,10,1735689659999999,15,3,5,7.5,0\n")
    df = parse_klines(raw)
    assert df.ts.iloc[0] == 1735689600000 and df.close.iloc[0] == 1.5 and df.trades.iloc[0] == 3


def test_gap_mask():
    idx = pd.date_range("2024-01-01", periods=10, freq="1h", tz="UTC").append(
        pd.date_range("2024-01-05", periods=10, freq="1h", tz="UTC"))
    ok = gap_mask(idx, "1h", warmup=3)
    assert ok.tolist() == [False] * 3 + [True] * 7 + [False] * 3 + [True] * 7


def test_live_source_drops_forming_candle():
    from coinbot.live.source import closed_only
    idx = pd.date_range("2024-01-01 00:00", periods=3, freq="1h", tz="UTC")
    df = pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=idx)
    now = pd.Timestamp("2024-01-01 02:30", tz="UTC")       # the 02:00 candle is still forming
    assert list(closed_only(df, "1h", now).close) == [1.0, 2.0]
    assert list(closed_only(df, "1h", pd.Timestamp("2024-01-01 03:00", tz="UTC")).close) == [1.0, 2.0, 3.0]
    w = pd.DataFrame({"close": [1.0, 2.0]}, index=pd.DatetimeIndex(["2024-01-01", "2024-01-08"], tz="UTC"))
    assert list(closed_only(w, "1w", pd.Timestamp("2024-01-10", tz="UTC")).close) == [1.0]
    m = pd.DataFrame({"close": [1.0, 2.0]}, index=pd.DatetimeIndex(["2024-01-01", "2024-02-01"], tz="UTC"))
    assert list(closed_only(m, "1M", pd.Timestamp("2024-02-15", tz="UTC")).close) == [1.0]
