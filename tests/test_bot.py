import math

import pandas as pd
import pytest

from coinbot.exchange.brokers import PaperBroker
from coinbot.live.bot import BotConfig, TradingBot


class FakeSource:
    def refresh(self, now=None):
        self.now = now


class FakePredictor:
    def __init__(self):
        self.edges = {}
        self.natr = 0.01

    def score(self, symbols, source):
        t = source.now - pd.Timedelta(hours=1)
        self.seen = list(symbols)
        rows = [{"symbol": s, "time": t, "close": 100.0, "natr": self.natr, "valid": True,
                 "adv_usd": getattr(self, "adv", {}).get(s, 1e9),
                 "p_dn": 0.0, "p_mid": 0.0, "p_up": 0.0, "edge": self.edges.get(s, 0.0)} for s in symbols]
        return pd.DataFrame(rows)


def make_bot(tmp_path, **kw):
    kw.setdefault("tf", "1h")
    cfg = BotConfig(exchange="paper", symbols=["A", "B", "C"], threshold=0.1, max_positions=2,
                    horizon=3, k_tp=2.0, k_sl=2.0, risk_per_trade=0.01, state_dir=str(tmp_path), **kw)
    broker = PaperBroker(cash=10_000, fee=0.0, slippage=0.0)
    for s in cfg.symbols:
        broker.set_price(s, 100.0)
    pred = FakePredictor()
    return TradingBot(cfg, broker, FakeSource(), pred), broker, pred


T0 = pd.Timestamp("2024-03-01 10:00", tz="UTC")


def test_opens_strongest_signals_within_limits(tmp_path):
    bot, broker, pred = make_bot(tmp_path)
    pred.edges = {"A": 0.2, "B": -0.4, "C": 0.15}
    bot.on_bar_close(T0)
    pos = bot.state["positions"]
    assert set(pos) == {"B", "A"}                 # two strongest, max_positions=2
    assert pos["B"].direction == -1 and pos["A"].direction == 1
    assert pos["A"].notional == pytest.approx(5000)   # 1% risk / (2 * 1% stop)
    assert pos["A"].sl == pytest.approx(100 * math.exp(-0.02))
    assert pos["B"].sl == pytest.approx(100 * math.exp(0.02))


def test_stop_and_take_profit_enforced(tmp_path):
    bot, broker, pred = make_bot(tmp_path)
    pred.edges = {"A": 0.3, "B": -0.3}
    bot.on_bar_close(T0)
    t1 = T0 + pd.Timedelta(hours=1)
    # A's bar dips through the stop; B's bar falls to the short take-profit
    bot.check_stops(t1, {"A": (100, 100.5, 97.0, 99), "B": (100, 100.2, 97.5, 98)})
    assert bot.state["positions"] == {}
    trades = pd.read_csv(tmp_path / "trades.csv")
    closes = trades[trades.action == "close"].set_index("symbol")
    assert closes.loc["A", "reason"] == "stop" and closes.loc["A", "pnl"] < 0
    assert closes.loc["B", "reason"] == "take_profit" and closes.loc["B", "pnl"] > 0


def test_time_exit_after_horizon(tmp_path):
    bot, broker, pred = make_bot(tmp_path)
    pred.edges = {"A": 0.3}
    bot.on_bar_close(T0)
    pred.edges = {}
    bot.on_bar_close(T0 + pd.Timedelta(hours=2))
    assert "A" in bot.state["positions"]
    bot.on_bar_close(T0 + pd.Timedelta(hours=3))
    assert "A" not in bot.state["positions"]


def test_daily_loss_limit_blocks_new_entries(tmp_path):
    bot, broker, pred = make_bot(tmp_path, daily_loss_limit=0.05)
    pred.edges = {"A": 0.3}
    bot.on_bar_close(T0)
    broker.cash -= 1000                            # -10% on the day
    bot.state["positions"].pop("A"); broker.pos.pop("A")
    pred.edges = {"B": 0.5}
    bot.on_bar_close(T0 + pd.Timedelta(hours=1))
    assert "B" not in bot.state["positions"]


def test_flatten_file_closes_all_and_halts(tmp_path):
    bot, broker, pred = make_bot(tmp_path)
    pred.edges = {"A": 0.3, "B": 0.3}
    bot.on_bar_close(T0)
    (tmp_path / "FLATTEN").write_text("")
    bot.on_bar_close(T0 + pd.Timedelta(hours=1))
    assert bot.state["positions"] == {} and bot.state["halted"]


def test_state_survives_restart(tmp_path):
    bot, broker, pred = make_bot(tmp_path)
    pred.edges = {"A": 0.3}
    bot.on_bar_close(T0)
    cash = broker.cash
    bot2, broker2, _ = make_bot(tmp_path)
    assert "A" in bot2.state["positions"] and bot2.state["positions"]["A"].direction == 1
    assert "A" in broker2.pos and broker2.cash == pytest.approx(cash)   # paper book restored
    broker2.set_price("A", 110.0)
    bot2._close("A", T0 + pd.Timedelta(hours=1), "manual")
    assert broker2.cash > cash                                          # the restored position really closed


def test_paper_funding_settles_every_8h(tmp_path):
    bot, broker, pred = make_bot(tmp_path)
    bot.source.funding = lambda s: pd.Series([0.001])
    pred.edges = {"A": 0.3, "B": -0.3}
    bot.on_bar_close(T0)                                   # long A, short B, 5000 notional each
    cash = broker.cash
    bot.settle_funding(T0)                                 # first call only records the slot
    assert broker.cash == pytest.approx(cash)
    bot.settle_funding(T0 + pd.Timedelta(hours=7))         # 17:00 -> crossed the 16:00 settlement
    assert broker.cash == pytest.approx(cash)              # long pays 5, short receives 5
    pred.edges = {}
    bot._close("B", T0 + pd.Timedelta(hours=7), "manual")
    cash = broker.cash
    bot.settle_funding(T0 + pd.Timedelta(hours=31))        # 17:00 next day: 00:00, 08:00, 16:00
    assert broker.cash == pytest.approx(cash - 3 * 5000 * 0.001)


def test_liquidity_floor_and_auto_universe(tmp_path):
    bot, broker, pred = make_bot(tmp_path, min_adv=20e6)
    bot.cfg.symbols = "auto"
    bot.source.candidates = lambda n: ["C", "A", "B", "D"][:n]
    broker.tradable = lambda s: s != "D"                   # D has no perpetual contract
    pred.adv = {"A": 5e6}                                  # A is too thin to trade
    pred.edges = {"A": 0.5, "B": 0.3, "C": 0.2}
    bot.on_bar_close(T0)
    assert pred.seen == ["C", "A", "B"]
    assert set(bot.state["positions"]) == {"B", "C"}
