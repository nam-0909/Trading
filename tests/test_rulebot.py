"""Rule bot: unit tests on synthetic prices, and a parity check against the research simulator
on real history (skipped when the local 1m archive is missing)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from coinbot.config import RAW
from coinbot.live import rulebot as RB
from coinbot.live.feed import Feed, base_for
from coinbot.research import bars as B
from coinbot.research.rules import Rule, TEMPLATES, conditions, signals
from coinbot.research.sim import simulate

MIN = 60_000


def synthetic_fetch(n_min: int = 20_000, seed: int = 0, symbols=("BTCUSDT", "ETHUSDT")):
    rng = np.random.default_rng(seed)
    t0 = 1_700_000_000_000 // MIN * MIN
    data = {}
    for s in symbols:
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n_min)))
        o = np.r_[c[0], c[:-1]]
        h = np.maximum(o, c) * (1 + rng.random(n_min) * 0.001)
        low = np.minimum(o, c) * (1 - rng.random(n_min) * 0.001)
        v = rng.random(n_min) * 10
        data[s] = pd.DataFrame({"ts": t0 + np.arange(n_min, dtype=np.int64) * MIN, "open": o, "high": h, "low": low,
                                "close": c, "volume": v, "quote_volume": v * c, "taker_buy_quote": v * c / 2,
                                "trades": np.ones(n_min, np.int64)})
    interval_min = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "2h": 120, "4h": 240}

    def fetch(symbol, interval, start_ms, end_ms, limit):
        b = interval_min[interval]
        df = data[symbol]
        if b != 1:
            r = B.resample_minutes(df, b)
            df = r.reset_index(drop=True)
            df.insert(0, "ts", r.index.as_unit("ns").asi8 // 1_000_000)
        ts = df["ts"].to_numpy()
        lo = 0 if start_ms is None else int(np.searchsorted(ts, start_ms))
        hi = len(ts) if end_ms is None else int(np.searchsorted(ts, end_ms, "right"))
        return df.iloc[lo:min(hi, lo + limit)].reset_index(drop=True)
    return fetch, t0, data


def test_base_for():
    assert base_for(1) == 1 and base_for(7) == 1 and base_for(45) == 15 and base_for(90) == 30
    assert base_for(60) == 60 and base_for(2880) == 1440 and base_for(10080) == 1440


def test_feed_bars_match_research_resampling():
    fetch, t0, data = synthetic_fetch()
    now = t0 + 15_000 * MIN
    feed = Feed(fetch, ["ETHUSDT"], [7, 15, 45], history=200)
    feed.warmup(now)
    for k in (7, 15, 45):
        got = feed.bars("ETHUSDT", k)
        ref = B.resample_minutes(data["ETHUSDT"][data["ETHUSDT"].ts < now], k)
        ref = ref.loc[got.index]
        assert got.index[-1].value // 10**6 + k * MIN <= now              # only closed bars
        np.testing.assert_allclose(got[["open", "high", "low", "close", "volume"]].to_numpy(),
                                   ref[["open", "high", "low", "close", "volume"]].to_numpy(), rtol=1e-12)
    # incremental updates give the same bars as a fresh warm-up
    for m in range(1, 50):
        feed.update(now + m * MIN)
    fresh = Feed(fetch, ["ETHUSDT"], [7, 15, 45], history=200)
    fresh.warmup(now + 49 * MIN)
    for k in (7, 15, 45):
        a, b = feed.bars("ETHUSDT", k), fresh.bars("ETHUSDT", k)
        common = a.index.intersection(b.index)
        assert len(common) > 100
        np.testing.assert_allclose(a.loc[common, "close"], b.loc[common, "close"])


def strategy(slots, symbols, lev=1.0, risk=None):
    return RB.Strategy([RB.Slot(i, tf, rule, side, share) for i, (tf, rule, side, share) in enumerate(slots)],
                       lev, risk or RB.Risk(daily_cap=1e9, kill=1e9, dd=1e9), symbols)


def test_paper_net_accounting():
    b = RB.PaperNet(1000.0, fee=0.0, slip=0.0)
    b.mark("X", 100, 100, 100, 100)
    b.trade("X", 2.0, 100.0)
    b.mark("X", 100, 110, 100, 110)
    assert b.equity() == pytest.approx(1020.0)
    b.trade("X", -3.0, 110.0)                    # flip to short 1
    b.mark("X", 110, 110, 100, 100)
    assert b.net()["X"] == pytest.approx(-1.0)
    assert b.equity() == pytest.approx(1030.0)
    b.protect("X", -1.0, 105.0)
    b.mark("X", 100, 106, 99, 104)               # disaster stop for the short hits
    assert b.net() == {}
    assert b.equity() == pytest.approx(1025.0)


def test_bot_daily_cap_blocks_new_entries():
    fetch, t0, _ = synthetic_fetch(n_min=30_000, seed=3)
    rule = Rule("tsmom", "", {"n": 12})
    strat = strategy([(15, rule, "both", 1.0)], ["ETHUSDT"], lev=1.0, risk=RB.Risk(daily_cap=1e-9, dd=1e9))
    feed = Feed(fetch, ["BTCUSDT", "ETHUSDT"], [15], history=400)
    start = t0 + 20_000 * MIN
    feed.warmup(start)
    bot = RB.RuleBot(strat, RB.PaperNet(10_000.0), feed)
    for m in range(1, 3000):
        bot.step(start + m * MIN)
    # with a ~zero cap, after the first losing exit of a day nothing new opens that day
    rows = pd.DataFrame(bot.closed)
    assert len(rows) > 0
    rows["day"] = pd.to_datetime(rows["time"]).dt.floor("D")
    rows["open_day"] = pd.to_datetime(rows["opened"]).dt.floor("D")
    for day, g in rows.groupby("day"):
        lost = g[g.pnl < 0]
        if len(lost) == 0:
            continue
        first_loss = pd.to_datetime(lost["time"]).min()
        later = rows[(pd.to_datetime(rows["opened"]) > first_loss) & (rows["open_day"] == day)]
        assert len(later) == 0


def research_trades(rule: Rule, sym: str, k: int, side: int, t0: int, t1: int):
    """Research simulator on full history, with entries allowed only after t0 (both start flat)."""
    from coinbot.research import scan as S
    x = S.coin_ctx(sym, k)
    cond = conditions(x)
    s = signals(rule, x, cond)
    close_ms = x.t + x.step
    allow = (close_ms > t0) & (close_ms <= t1)
    z = np.zeros(x.n, bool)
    le = np.asarray(s["le"], bool) & allow if side > 0 else z
    se = np.asarray(s["se"], bool) & allow if side < 0 else z
    ei, xi, dr, gr, rs = simulate(x.t, x.o, x.h, x.l, x.c, x.natr(), le, se, np.asarray(s["lx"], bool),
                                  np.asarray(s["sx"], bool), float(s["sl"]), float(s["tp"]), int(s["hold"]),
                                  S.gap_ms(k))
    keep = close_ms[xi] <= t1
    return pd.DataFrame({"opened": close_ms[ei][keep], "exit_bar_close": close_ms[xi][keep], "dir": dr[keep],
                         "entry": x.c[ei][keep], "ret": gr[keep], "reason": rs[keep]})


@pytest.mark.skipif(not (RAW / "spot" / "1m" / "ETHUSDT.parquet").exists(), reason="no local 1m archive")
def test_replay_matches_research_simulator():
    slots = [(15, Rule("bb_rev", "", TEMPLATES["bb_rev"][2][0]), "both", 0.5),
             (60, Rule("ema_x", "", {"f": 5, "s": 20, "sl": 3}), "both", 0.5)]
    syms = ["ETHUSDT", "SOLUSDT"]
    strat = strategy(slots, syms)
    start, days = "2026-11-25", 3
    bot = RB.replay(strat, start, days, symbols=syms)
    t0 = int(pd.Timestamp(start, tz="UTC").value // 10**6)
    t1 = t0 + days * 86_400_000
    got = pd.DataFrame(bot.closed)
    matched = total = 0
    for i, (k, rule, side, _) in enumerate(slots):
        for sym in syms:
            for d in (1, -1):
                ref = research_trades(rule, sym, k, d, t0, t1)
                mine = got[(got.rule == rule.key()) & (got.symbol == sym) & (got.dir == d)]
                for r in ref.itertuples():
                    total += 1
                    m = mine[mine.opened_ms == r.opened]
                    if len(m) != 1:
                        continue
                    m = m.iloc[0]
                    in_bar = r.exit_bar_close - k * MIN < m.exit_ms <= r.exit_bar_close
                    if in_bar and abs(m.entry / r.entry - 1) < 1e-9:
                        matched += 1
    print(f"parity: {matched}/{total} research trades reproduced by the bot")
    assert total >= 10
    assert matched / total >= 0.95, f"{matched}/{total} research trades reproduced by the bot"


def test_profit_lock_keeps_the_days_gain():
    fetch, t0, data = synthetic_fetch(n_min=30_000, seed=6)
    eth = data["ETHUSDT"]
    jump_at = 25_000
    # flat, then +12% in 30 minutes, then flat again
    flat0 = np.full(jump_at, 100.0)
    up = 100 * np.exp(np.linspace(0, 0.12, 30))[1:]
    c = np.r_[flat0, up, np.full(len(eth) - jump_at - 29, up[-1])]
    eth["close"] = c
    eth["open"] = np.r_[c[0], c[:-1]]
    eth["high"] = np.maximum(eth["open"], c) * 1.0002
    eth["low"] = np.minimum(eth["open"], c) * 0.9998
    rule = Rule("pair", "", {"a": "RSI14<30", "b": "ADX>30", "hold": 0})
    strat = strategy([(15, rule, "long", 1.0)], ["ETHUSDT"], lev=1.0,
                     risk=RB.Risk(daily_cap=1.0, kill=1e9, dd=1e9, lock=0.02))
    feed = Feed(fetch, ["BTCUSDT", "ETHUSDT"], [15], history=400)
    start = t0 + (jump_at - 60) * MIN
    feed.warmup(start)
    bot = RB.RuleBot(strat, RB.PaperNet(10_000.0, fee=0.0, slip=0.0), feed)
    bot.step(start + MIN)
    px = bot.px["ETHUSDT"]
    v = RB.VPos(0, "ETHUSDT", 1, 10_000.0 / px, px, 0.0, 0.0, 0, 0, start + MIN)
    bot.st.vpos[v.key] = v
    bot._rebalance(start + MIN)
    day0 = bot.st.day
    for m in range(2, 200):
        bot.step(start + m * MIN)
        if bot.st.killed_day == bot.st.day:
            break
    assert bot.st.day == day0, "the jump should happen inside one UTC day"
    assert bot.st.killed_day == bot.st.day, "profit lock did not fire"
    assert bot.st.vpos == {} and bot.broker.net().get("ETHUSDT", 0.0) == 0.0
    assert any(r["why"] == "profit lock" for r in bot.closed)
    gain = bot.broker.equity() / bot.st.day_start - 1
    assert 0.02 <= gain < 0.03          # locked just past +2% (checked each minute), not the full +12%
    assert not bot._may_open(bot.closed[-1]["exit_ms"] + MIN)


def test_portfolio_replay_profit_lock_and_kill_switch():
    from coinbot.research.portfolio import HOUR_MS, _replay
    # one coin, hourly closes; trade 0 is long from hour 1 to hour 20 (+10% by then), trade 1 short
    # from hour 25 to hour 45 while the price rises 10%
    nh = 72
    path = np.r_[np.full(2, 100.0), np.linspace(100, 110, 19), np.full(4, 110.0),
                 np.linspace(110, 121, 21), np.full(nh - 46, 121.0)]
    close_h = path[None, :nh].copy()
    t_in = np.array([1 * HOUR_MS + 1, 25 * HOUR_MS + 1], np.int64)
    t_out = np.array([20 * HOUR_MS + 1, 45 * HOUR_MS + 1], np.int64)
    d = np.array([1.0, -1.0])
    entry = np.array([100.0, 110.0])
    exitp = np.array([110.0, 121.0])
    net = d * (exitp / entry - 1)
    args = (np.zeros(2, np.int64), np.zeros(2, np.int64), t_in, t_out, d, net, entry, exitp,
            np.array([1.0]), np.ones(nh // 24 + 1), close_h, 0, nh, 1.0, 1e9)
    one = np.ones(2)
    mtm, _, taken, killed, _, stop = _replay(*args, 1e9, 1e9, 3, 1e9, one)        # no kill, no lock
    assert taken.all() and not killed.any()
    assert mtm[0] == pytest.approx(0.10, abs=1e-9) and mtm[1] == pytest.approx(-0.10, abs=1e-9)
    mtm, _, _, _, notional, _ = _replay(*args, 1e9, 1e9, 3, 1e9, np.array([0.5, 2.0]))   # per-trade size
    assert notional[0] == pytest.approx(0.5) and mtm[0] == pytest.approx(0.05, abs=1e-9)
    mtm, _, taken, killed, _, stop = _replay(*args, 0.03, 1e9, 3, 0.02, one)     # kill 3%, lock 2%
    assert killed.all() and list(stop[:2]) == [1, -1]
    assert 0.02 < mtm[0] < 0.03                 # locked at the first hourly mark past +2%
    assert -0.04 < mtm[1] < -0.03               # killed at the first hourly mark past -3%


def test_day_filters_use_only_earlier_days():
    import pandas as pd
    from coinbot.research import filters as F
    # 300 days rising, then 300 falling; the SMA200 filter must flip only after the close crosses it
    n = 600
    c = np.r_[np.linspace(100, 400, 300), np.linspace(400, 100, 300)]
    idx = pd.date_range("2021-01-01", periods=n, freq="D", tz="UTC")
    daily = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c}, index=idx)
    fng = pd.DataFrame({"ts": idx.as_unit("ns").asi8 // 1_000_000, "fng": np.where(np.arange(n) == 250, 90, 50)})
    tab = F.table(daily, fng=fng, funding=pd.DataFrame({"ts": [], "funding_rate": []}))
    day_ms = lambda i: int(idx[i].value // 1_000_000)
    # day 250 (rising, above SMA200): long allowed, short not
    t = np.array([day_ms(250) + 3_600_000] * 2)
    assert list(F.allowed(tab, ["sma200"], t, np.array([1, -1]))) == [True, False]
    # extreme greed is published for day 250, so it blocks longs on day 251, not on day 250
    assert F.allowed(tab, ["fng"], t[:1], np.array([1]))[0]
    t251 = np.array([day_ms(251) + 3_600_000])
    assert not F.allowed(tab, ["fng"], t251, np.array([1]))[0]
    # early days without an SMA pass
    assert F.allowed(tab, ["sma200"], np.array([day_ms(10)]), np.array([-1]))[0]
    # weekend: 2021-01-02 was a Saturday
    assert not F.allowed(tab, ["noweekend"], np.array([day_ms(1) + 1]), np.array([1]))[0]
    with pytest.raises(ValueError):
        F.allowed(tab, ["nope"], t, np.array([1, 1]))


def _daily_source(rng_from=0.01, rng_to=0.03, n=400):
    """Daily BTC bars before a day, with ranges widening towards the end (yesterday is volatile)."""
    def get(day_ms):
        idx = pd.date_range(end=pd.Timestamp(day_ms - RB.DAY_MS, unit="ms", tz="UTC"), periods=n, freq="D")
        r = np.linspace(rng_from, rng_to, n)
        c = np.full(n, 100.0)
        return pd.DataFrame({"open": c, "high": c * (1 + r), "low": c * (1 - r), "close": c}, index=idx)
    return get


def test_bot_day_filters_and_vol_size(monkeypatch):
    from coinbot.research import filters as F
    fetch, t0, _ = synthetic_fetch(n_min=30_000, seed=3)
    monkeypatch.setattr(F, "HALVINGS", ("2023-11-01",))     # days after it: no shorts under "cycle"
    rule = Rule("tsmom", "", {"n": 12})
    base = strategy([(15, rule, "both", 1.0)], ["ETHUSDT"])
    strat = RB.Strategy(base.slots, 1.0, base.risk, ["ETHUSDT"], None, ["cycle"], True)
    feed = Feed(fetch, ["BTCUSDT", "ETHUSDT"], [15], history=400)
    start = t0 + 20_000 * MIN
    feed.warmup(start)
    bot = RB.RuleBot(strat, RB.PaperNet(10_000.0), feed, daily=_daily_source())
    seen, opened = set(), 0
    for m in range(1, 4000):
        bot.step(start + m * MIN)
        g = bot.st.gate
        assert g["long"] and not g["short"]
        assert 0.5 <= g["mult"] < 1.0                     # yesterday more volatile than the year's median
        for k, v in bot.st.vpos.items():
            if k in seen:
                continue
            seen.add(k)
            opened += 1
            assert v.d == 1, "a short opened on a day the cycle filter blocks shorts"
            assert v.qty * v.entry == pytest.approx(bot.st.day_start * g["mult"], rel=1e-9)
    assert opened >= 1
    # control: the same bot without filters does open shorts in this window
    feed_c = Feed(fetch, ["BTCUSDT", "ETHUSDT"], [15], history=400)
    feed_c.warmup(start)
    ctrl = RB.RuleBot(base, RB.PaperNet(10_000.0), feed_c)
    shorts = set()
    for m in range(1, 4000):
        ctrl.step(start + m * MIN)
        shorts |= {k for k, v in ctrl.st.vpos.items() if v.d < 0}
    assert shorts
    # the same numbers as the research table
    day = (start + 3999 * MIN) // RB.DAY_MS
    tab = F.table(_daily_source()(day * RB.DAY_MS), fng=pd.DataFrame({"ts": [], "fng": []}),
                  funding=pd.DataFrame({"ts": [], "funding_rate": []}))
    assert bot.st.gate["mult"] == pytest.approx(F.vol_mult(tab, np.array([day * RB.DAY_MS]))[0])
    # no daily bars: nothing new opens
    feed2 = Feed(fetch, ["BTCUSDT", "ETHUSDT"], [15], history=400)
    feed2.warmup(start)
    empty = lambda day_ms: pd.DataFrame(columns=["open", "high", "low", "close"])
    bot2 = RB.RuleBot(strat, RB.PaperNet(10_000.0), feed2, daily=empty)
    for m in range(1, 1500):
        bot2.step(start + m * MIN)
    assert bot2.st.vpos == {} and bot2.closed == []


def test_strategy_file_with_filters(tmp_path):
    import json
    from coinbot.config import ROOT
    js = json.loads((ROOT / "config" / "rules_strategy.json").read_text())
    js["filters"], js["vol_size"] = ["cycle", "sma200"], True
    p = tmp_path / "s.json"
    p.write_text(json.dumps(js))
    st = RB.load_strategy(p)
    assert st.filters == ["cycle", "sma200"] and st.vol_size
    js["filters"] = ["fng"]                                  # needs data the bot does not fetch
    p.write_text(json.dumps(js))
    with pytest.raises(ValueError):
        RB.load_strategy(p)


def test_kill_switch_closes_everything_on_a_crash():
    fetch, t0, data = synthetic_fetch(n_min=30_000, seed=5)
    eth = data["ETHUSDT"]
    crash_at = 25_000
    # steady rise, then -12% in 30 minutes
    up = 100 * np.exp(np.linspace(0, 0.3, crash_at))
    down = up[-1] * np.exp(np.linspace(0, -0.12, 30))[1:]
    flat = np.full(len(eth) - crash_at - 29, down[-1])
    c = np.r_[up, down, flat]
    eth["close"] = c
    eth["open"] = np.r_[c[0], c[:-1]]
    eth["high"] = np.maximum(eth["open"], c) * 1.0002
    eth["low"] = np.minimum(eth["open"], c) * 0.9998
    rule = Rule("pair", "", {"a": "RSI14<30", "b": "ADX>30", "hold": 0})     # no exit signal of its own
    strat = strategy([(15, rule, "long", 1.0)], ["ETHUSDT"], lev=1.0,
                     risk=RB.Risk(daily_cap=1.0, kill=0.02, dd=1e9))
    feed = Feed(fetch, ["BTCUSDT", "ETHUSDT"], [15], history=400)
    start = t0 + (crash_at - 2_000) * MIN
    feed.warmup(start)
    bot = RB.RuleBot(strat, RB.PaperNet(10_000.0, fee=0.0, slip=0.0), feed)
    bot.step(start + MIN)
    px = bot.px["ETHUSDT"]
    # a long worth the whole equity, held by the bot (no stop): only the kill switch can save the day
    v = RB.VPos(0, "ETHUSDT", 1, 10_000.0 / px, px, 0.0, 0.0, 0, 0, start + MIN)
    bot.st.vpos[v.key] = v
    bot._rebalance(start + MIN)
    assert bot.broker.net()["ETHUSDT"] > 0
    for m in range(2, 2_100):
        bot.step(start + m * MIN)
        if bot.st.killed_day == bot.st.day:
            break
    assert bot.st.killed_day == bot.st.day, "kill switch did not fire"
    assert bot.st.vpos == {}
    assert any(r["why"] == "kill switch" for r in bot.closed)
    # the day's loss is close to the 2% threshold (checked each minute), not the full 12% drop
    assert bot.broker.equity() / bot.st.day_start - 1 > -0.03
    # nothing opens again that day
    kill_ms = bot.closed[-1]["exit_ms"]
    end_of_day = (kill_ms // 86_400_000 + 1) * 86_400_000
    for m in range(1, int((end_of_day - kill_ms) // MIN)):
        bot.step(kill_ms + m * MIN)
    assert bot.st.vpos == {}


def test_stops_missed_during_downtime_are_caught_up():
    fetch, t0, data = synthetic_fetch(n_min=30_000, seed=7)
    rule = Rule("pair", "", {"a": "RSI14<30", "b": "ADX>30", "hold": 0})
    strat = strategy([(15, rule, "long", 1.0)], ["ETHUSDT"])
    feed = Feed(fetch, ["BTCUSDT", "ETHUSDT"], [15], history=400)
    start = t0 + 20_000 * MIN
    feed.warmup(start)
    bot = RB.RuleBot(strat, RB.PaperNet(10_000.0), feed)
    bot.step(start + MIN)
    eth = data["ETHUSDT"].set_index("ts")
    later = eth.loc[start + MIN: start + 40 * MIN]
    stop = float(later["low"].min()) * 1.0005            # a stop that the next 40 minutes do reach
    hit = int(later.index[(later["low"] <= stop).to_numpy().argmax()])
    px = bot.px["ETHUSDT"]
    v = RB.VPos(0, "ETHUSDT", 1, 1.0, px, stop, 0.0, 0, 0, start + MIN)
    bot.st.vpos[v.key] = v
    bot.step(start + 41 * MIN)                            # the bot was down for 40 minutes
    assert bot.st.vpos == {}
    row = bot.closed[-1]
    assert row["why"] == "stop" and row["exit_ms"] == hit + MIN


class MinNotionalNet(RB.PaperNet):
    """A paper broker that, like the exchange, skips orders worth less than `minimum`."""

    def __init__(self, cash, minimum):
        super().__init__(cash, fee=0.0, slip=0.0)
        self.minimum = minimum

    def trade(self, symbol, dq, px):
        cur = self.qty.get(symbol, 0.0)
        closing = cur and abs(cur + dq) < abs(cur)
        if abs(dq) * px < self.minimum and not closing:
            return 0.0
        return super().trade(symbol, dq, px)


def test_order_below_exchange_minimum_is_not_mistaken_for_an_external_close():
    fetch, t0, _ = synthetic_fetch(n_min=30_000, seed=9)
    rule = Rule("pair", "", {"a": "RSI14<30", "b": "ADX>30", "hold": 0})
    strat = strategy([(15, rule, "long", 0.5), (15, rule, "long", 0.5)], ["ETHUSDT"])
    feed = Feed(fetch, ["BTCUSDT", "ETHUSDT"], [15], history=400)
    start = t0 + 20_000 * MIN
    feed.warmup(start)
    bot = RB.RuleBot(strat, MinNotionalNet(10_000.0, minimum=100.0), feed)
    bot.step(start + MIN)
    px = bot.px["ETHUSDT"]
    small = RB.VPos(0, "ETHUSDT", 1, 50.0 / px, px, 0.0, 0.0, 0, 0, start + MIN)    # 50 USDT: skipped
    bot.st.vpos[small.key] = small
    bot._rebalance(start + MIN)
    assert bot.broker.net() == {} and bot.st.sent["ETHUSDT"] == 0.0
    assert bot.st.stop_side.get("ETHUSDT", 0) == 0            # no disaster stop without a position
    bot._rebalance(start + 2 * MIN)
    assert small.key in bot.st.vpos                           # still held virtually, not "closed by exchange"
    assert not any(r["why"] == "closed by exchange" for r in bot.closed)
    # once the exchange really closes a position the bot holds, the virtual positions are dropped
    big = RB.VPos(1, "ETHUSDT", 1, 500.0 / px, px, 0.0, 0.0, 0, 0, start + MIN)
    bot.st.vpos[big.key] = big
    bot._rebalance(start + 3 * MIN)
    assert bot.broker.net()["ETHUSDT"] > 0
    bot.broker.qty["ETHUSDT"] = 0.0                           # e.g. the disaster stop fired
    bot._rebalance(start + 4 * MIN)
    assert bot.st.vpos == {}
    assert sum(r["why"] == "closed by exchange" for r in bot.closed) == 2


def test_daily_universe_limits_entries_and_keeps_open_positions():
    day = 86_400_000
    fetch, t0, _ = synthetic_fetch(n_min=34_000, seed=11, symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT"))
    rule = Rule("tsmom", "", {"n": 12})
    strat = RB.Strategy([RB.Slot(0, 15, rule, "both", 1.0)], 1.0, RB.Risk(daily_cap=1e9, kill=1e9, dd=1e9),
                        [], {"top_n": 1})
    start = (t0 + 20_000 * MIN) // day * day + day - 300 * MIN          # 5 hours before a midnight
    members = lambda d: ["ETHUSDT"] if (d // day) % 2 == 0 else ["SOLUSDT"]
    calls = []

    def universe(day_ms):
        calls.append(day_ms)
        return members(day_ms)

    feed = Feed(fetch, ["BTCUSDT"], [15], history=400)
    feed.warmup(start)
    bot = RB.RuleBot(strat, RB.PaperNet(10_000.0, fee=0.0, slip=0.0), feed, universe=universe)
    held_over = set()
    end = start + 3 * day
    for now in range(start + MIN, end, MIN):
        bot.step(now)
        today = members(now // day * day)
        for v in bot.st.vpos.values():
            if v.opened == now:
                assert v.symbol in today, "opened a position on a coin outside today's universe"
            elif v.symbol not in today:
                held_over.add(v.key)                     # opened yesterday, coin left the universe today
        need = {"BTCUSDT"} | set(today) | {v.symbol for v in bot.st.vpos.values()}
        assert need <= set(feed.symbols)
        for extra in set(feed.symbols) - need:          # dropped at the next step, after its last exit
            assert any(r["symbol"] == extra and r["exit_ms"] == now for r in bot.closed[-20:])
        assert bot._size() == pytest.approx(bot.st.day_start)       # leverage 1 / one member
    assert sorted(set(calls)) == [d * day for d in range((start + MIN) // day, (end - MIN) // day + 1)]
    assert len(set(calls)) == len(calls)                 # asked once a day
    assert held_over, "no position was carried into a day its coin was not a member"
    closed = pd.DataFrame(bot.closed)
    carried = closed[closed.apply(lambda r: f"0|{r.symbol}|{r.dir}" in held_over and
                                  r.symbol not in members(r.exit_ms // day * day), axis=1)]
    assert len(carried) > 0                              # ... and the bot still closed it by its own rules


class _FakeCoinone:
    """KRW spot account: market buys spend KRW at the ask, market sells need the coin."""

    def __init__(self, krw: float, btc: float = 0.0, last: float = 100_000_000.0):
        self.bal = {"KRW": krw, "BTC": btc}
        self.last = last
        self.orders = []

    def ticker(self, target):
        return {"last": self.last, "bid": self.last - 10_000, "ask": self.last + 10_000}

    def balances(self):
        return dict(self.bal)

    def market_buy(self, target, krw_amount):
        assert krw_amount <= self.bal["KRW"] + 1e-6
        self.orders.append(("BUY", krw_amount))
        self.bal["KRW"] -= krw_amount
        self.bal["BTC"] += krw_amount / (self.last + 10_000)

    def market_sell(self, target, qty):
        assert qty <= self.bal["BTC"] + 1e-12, "sold more than held (a short)"
        self.orders.append(("SELL", qty))
        self.bal["BTC"] -= qty
        self.bal["KRW"] += qty * (self.last - 10_000)


def test_coinone_spot_broker_is_long_only_and_respects_minimum():
    from coinbot.live.rulebot import CoinoneNet
    ex = _FakeCoinone(krw=1_000_000.0)
    br = CoinoneNet(ex, pause=0.0)
    br.mark("BTCUSDT", 70_000, 70_000, 70_000, 70_000)         # 1 USDT = 1,428.6 KRW here
    assert abs(br.equity() - 1_000_000 * 70_000 / 100_000_000) < 1e-6
    assert br.trade("BTCUSDT", 0.00002, 70_000) == 0.0          # 2,000 KRW: below the 5,000 KRW minimum
    got = br.trade("BTCUSDT", 0.003, 70_000)                      # about 300,000 KRW
    assert got > 0 and abs(got - ex.bal["BTC"]) < 1e-12
    assert br.net() == {"BTCUSDT": ex.bal["BTC"]}
    got2 = br.trade("BTCUSDT", 1.0, 70_000)                       # far more than the cash: capped
    assert got2 > 0 and ex.bal["KRW"] >= 0
    held = ex.bal["BTC"]
    sold = br.trade("BTCUSDT", -5.0, 70_000)                      # asks to go short: only sells what it has
    assert abs(sold + held) < 1e-8 and ex.bal["BTC"] >= 0
    assert br.net() == {}


def test_coinone_needs_long_only_strategy(tmp_path):
    from coinbot.live import rulebot as RB
    with pytest.raises(SystemExit, match="longonly"):
        RB.run("paper", False, 700.0, RB.STRATEGY, "coinone")
    s = RB.load_strategy(RB.STRATEGY.parent / "rules_strategy_coinone.json")
    assert "longonly" in s.filters and all(sl.side in ("long", "both") for sl in s.slots)


def test_costs_from_env(monkeypatch):
    from coinbot.research import scan as S
    monkeypatch.setenv("COINBOT_COSTS", "fee_taker=0,fee_maker=0,slippage=0.0002,funding_8h=0")
    c = S._costs_from_env()
    assert (c.fee_taker, c.fee_maker, c.slippage, c.funding_8h, c.stop_extra) == (0.0, 0.0, 0.0002, 0.0, 0.0002)
    monkeypatch.setenv("COINBOT_COSTS", "fee=0")
    with pytest.raises(ValueError):
        S._costs_from_env()
    monkeypatch.delenv("COINBOT_COSTS")
    assert S._costs_from_env() == S.Costs()


def test_coinone_strategies_are_long_only_and_spot_sized():
    for name in ("rules_strategy_coinone.json", "rules_strategy_coinone_slow.json"):
        s = RB.load_strategy(RB.STRATEGY.parent / name)
        assert "longonly" in s.filters
        mx = 2.0 if s.vol_size else 1.0
        assert s.leverage * mx <= 1.0 + 1e-9            # spot: never more than the account


class _FakeChart:
    """Coinone chart: bars every `step` ms up to `last`, newest first, `size` per call, ending at `timestamp`."""

    def __init__(self, first: int, last: int, step: int = 60_000):
        self.first, self.last, self.step, self.calls = first, last, step, 0

    def chart(self, target, interval, size=500, timestamp=None):
        self.calls += 1
        end = min(timestamp, self.last) // self.step * self.step
        ts = np.arange(end, max(end - size * self.step, self.first - self.step), -self.step)
        ts = ts[ts >= self.first]
        idx = pd.to_datetime(ts, unit="ms", utc=True)
        px = 1e8 + ts / 1e6
        return pd.DataFrame({"open": px, "high": px + 1, "low": px - 1, "close": px, "volume": 1.0,
                             "quote_volume": px}, index=idx)


def test_coinone_fetch_pages_and_caches():
    from coinbot.live.feed import CoinoneFetch
    t0 = 1_700_000_000_000 // 60_000 * 60_000
    fake = _FakeChart(t0, t0 + 5_000 * 60_000)
    f = CoinoneFetch(fake, pause=0.0)
    df = f("BTCUSDT", "1m", t0 + 100 * 60_000, t0 + 2_000 * 60_000, 1000)
    assert len(df) == 1000 and df.ts.iloc[0] == t0 + 100 * 60_000          # oldest first, from start
    assert (np.diff(df.ts) == 60_000).all()
    df2 = f("BTCUSDT", "1m", t0 + 1_100 * 60_000, t0 + 2_000 * 60_000, 1000)
    assert df2.ts.iloc[0] == t0 + 1_100 * 60_000 and df2.ts.iloc[-1] == t0 + 2_000 * 60_000
    n = fake.calls
    f("BTCUSDT", "1m", t0 + 1_500 * 60_000, t0 + 2_000 * 60_000, 1000)      # all cached: no call
    assert fake.calls == n
    new = f("BTCUSDT", "1m", t0 + 2_001 * 60_000, t0 + 2_003 * 60_000, 1000)  # one more page for new bars
    assert fake.calls == n + 1 and list(new.ts) == [t0 + k * 60_000 for k in (2001, 2002, 2003)]
    with pytest.raises(ValueError):
        f("BTCUSDT", "8h", None, t0, 10)


def test_coinone_fetch_fills_gaps_like_1m_bars():
    from coinbot.live.feed import CoinoneFetch
    t0 = 1_700_000_100_000 // 300_000 * 300_000
    fake = _FakeChart(t0, t0 + 100 * 300_000, step=300_000)
    real_chart = fake.chart

    def gappy(target, interval, size=500, timestamp=None):        # Coinone leaves out bars without trades
        df = real_chart(target, interval, size, timestamp)
        ms = df.index.as_unit("ns").asi8 // 1_000_000
        return df[~((ms >= t0 + 40 * 300_000) & (ms < t0 + 45 * 300_000))]
    fake.chart = gappy
    df = CoinoneFetch(fake, pause=0.0)("BTCUSDT", "5m", t0, t0 + 100 * 300_000, 1000)
    assert len(df) == 101 and (np.diff(df.ts) == 300_000).all()
    gap = df[(df.ts >= t0 + 40 * 300_000) & (df.ts < t0 + 45 * 300_000)]
    before = df[df.ts == t0 + 39 * 300_000].close.iloc[0]
    assert (gap[["open", "high", "low", "close"]] == before).all().all() and (gap.volume == 0).all()


def test_days_file_and_daily_journal(tmp_path, monkeypatch):
    """The bot writes one equity row per UTC day; the journal turns state, trades and days into a Korean report."""
    from coinbot.live import journal as J
    fetch, t0, _ = synthetic_fetch(n_min=30_000, seed=3)
    rule = Rule("tsmom", "", {"n": 12})
    strat = strategy([(15, rule, "both", 1.0)], ["BTCUSDT"], lev=1.0, risk=RB.Risk(daily_cap=1.0, dd=1e9))
    feed = Feed(fetch, ["BTCUSDT"], [15], history=400)
    start = t0 + 20_000 * MIN
    feed.warmup(start)
    tag = "t"
    bot = RB.RuleBot(strat, RB.PaperNet(10_000.0), feed, state_path=tmp_path / f"rulebot_state_{tag}.json",
                     trades_path=tmp_path / f"rulebot_trades_{tag}.csv", days_path=tmp_path / f"rulebot_days_{tag}.csv")
    for m in range(1, 5000):
        bot.step(start + m * MIN)
    days = pd.read_csv(tmp_path / f"rulebot_days_{tag}.csv")
    n_days = (start + 4999 * MIN) // J.DAY_MS - start // J.DAY_MS
    # a row when the bot first starts, then one at each 00:00 UTC
    assert len(days) == n_days + 1 and (days.ms.iloc[1:] % J.DAY_MS < 2 * MIN).all() and days.btc.gt(0).all()
    assert bot.st.start_ms == days.ms.iloc[0] and bot.st.start_equity == 10_000.0
    tab = J.daily_table(bot.st.__dict__, days)
    assert len(tab) == n_days and np.allclose(tab.eq0.iloc[1:].to_numpy(), tab.eq1.iloc[:-1].to_numpy())
    day, md = J.journal(tag=tag, state_dir=tmp_path, final=True, now_ms=start + 4999 * MIN)
    assert day == tab.day.iloc[-1] and "모의매매 일지" in md and "최종 평가" in md
    trades = pd.read_csv(tmp_path / f"rulebot_trades_{tag}.csv")
    t_last = tab.iloc[-1]
    n_today = int(((trades.exit_ms >= t_last.t0) & (trades.exit_ms < t_last.t1)).sum())
    assert (f"끝난 거래 {n_today}건" in md) if n_today else ("끝난 거래 없음" in md)
    monkeypatch.setattr(J, "OUT", tmp_path)
    idx = J.update_index(tag, tmp_path)
    assert idx.count("](20") == n_days


def _tick_bot(risk=None):
    fetch, t0, _ = synthetic_fetch(n_min=3_000, seed=5, symbols=("BTCUSDT",))
    strat = strategy([(15, Rule("tsmom", "", {"n": 12}), "long", 1.0)], ["BTCUSDT"], risk=risk)
    feed = Feed(fetch, ["BTCUSDT"], [15], history=400)
    t = t0 + 2_000 * MIN
    feed.warmup(t)
    bot = RB.RuleBot(strat, RB.PaperNet(10_000.0, fee=0.0, slip=0.0), feed, min_order=1.0)
    bot.step(t)
    return bot, t, bot.px["BTCUSDT"]


def _hold(bot, t, qty, entry, stop=0.0, tp=0.0):
    v = RB.VPos(0, "BTCUSDT", 1, qty, entry, stop, tp, 0, opened=t)
    bot.st.vpos[v.key] = v
    bot._rebalance(t)
    assert bot.broker.net()["BTCUSDT"] == pytest.approx(qty)
    return v


def test_tick_stop_acts_within_the_minute():
    bot, t, px = _tick_bot()
    v = _hold(bot, t, 10.0, px, stop=px * 0.99, tp=px * 1.02)
    assert not bot.tick(t + 5_000, "BTCUSDT", px * 0.995, px * 0.9949, px * 0.9951)     # above the stop
    assert v.key in bot.st.vpos
    # the last trade crosses the stop: closed at once at the bid, and the account follows
    assert bot.tick(t + 6_000, "BTCUSDT", px * 0.989, px * 0.9888, px * 0.9892)
    assert not bot.st.vpos and bot.broker.net() == {}
    row = bot.closed[-1]
    assert row["why"] == "stop" and row["exit"] == pytest.approx(px * 0.9888) and row["exit_ms"] == t + 6_000


def test_tick_take_profit_and_kill_switch():
    bot, t, px = _tick_bot()
    _hold(bot, t, 10.0, px, tp=px * 1.01)
    assert bot.tick(t + 2_000, "BTCUSDT", px * 1.011, px * 1.0105, px * 1.0112)
    assert bot.closed[-1]["why"] == "take-profit" and bot.closed[-1]["exit"] == pytest.approx(px * 1.0105)

    bot, t, px = _tick_bot(risk=RB.Risk(daily_cap=1e9, kill=0.03, dd=1e9))
    _hold(bot, t, 9_000.0 / px, px)                  # 90% of equity, no stop of its own
    assert not bot.tick(t + 2_000, "BTCUSDT", px * 0.98, px * 0.98, px * 0.9801)      # day -1.8%
    assert bot.tick(t + 3_000, "BTCUSDT", px * 0.96, px * 0.9599, px * 0.9601)        # day -3.6%
    assert bot.closed[-1]["why"] == "kill switch" and not bot.st.vpos and bot.st.killed_day == bot.st.day


def test_tick_reader_records_and_skips_stale(tmp_path):
    from coinbot.live.ticks import FIELDS, TickReader

    class Client:
        def ticker(self, target):
            return {"ts": 1_000_000, "last": 100.0, "bid": 99.0, "ask": 101.0, "bid_qty": 1.0, "ask_qty": 2.0}

    class Down:
        def ticker(self, target):
            raise ConnectionError("down")

    r = TickReader(Client(), out_dir=tmp_path)
    assert r.read(now_ms=1_000_500)["bid"] == 99.0
    assert r.read(now_ms=1_060_000) is None                # a minute old: kept in the record, not acted on
    assert TickReader(Down(), out_dir=tmp_path).read(now_ms=1_070_000) is None
    rows = pd.read_csv(next(tmp_path.glob("BTC_*.csv")))
    assert list(rows.columns) == FIELDS and len(rows) == 2


def test_coinone_equity_between_minutes_needs_no_api_call():
    c = _FakeCoinone(1_000_000.0, btc=0.01, last=100_000_000.0)
    b = RB.CoinoneNet(c, pause=0)
    b.mark("BTCUSDT", *[100_000_000.0] * 4)
    assert b.equity() == pytest.approx(2_000_000.0)
    calls = []
    c.balances = lambda: calls.append(1) or dict(c.bal)
    assert b.equity_at({"BTCUSDT": 90_000_000.0}) == pytest.approx(1_900_000.0) and not calls
