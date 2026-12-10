"""Run the bot.

    # paper trading on live prices (no keys, no orders)
    python -m coinbot.live.run --config config/bot.toml

    # Binance futures TESTNET (play money): set exchange="binance", network="testnet" and keys
    python -m coinbot.live.run --config config/bot.toml

    # real money: network="live" in the config AND the --live flag
    python -m coinbot.live.run --config config/bot.toml --live

    # replay the bot bar-by-bar over archived history with a paper account
    python -m coinbot.live.run replay --days 14

Keys come from environment variables (BINANCE_API_KEY / BINANCE_API_SECRET,
COINONE_ACCESS_TOKEN / COINONE_SECRET_KEY) or from config/secrets.toml, which git ignores.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tomllib
from dataclasses import fields
from pathlib import Path

import pandas as pd

from coinbot.config import MODELS, ROOT
from coinbot.exchange.binance_futures import BinanceFutures
from coinbot.exchange.brokers import BinanceFuturesBroker, CoinoneSpotBroker, PaperBroker
from coinbot.exchange.coinone import Coinone
from coinbot.live.bot import BotConfig, TradingBot
from coinbot.live.source import LiveSource, ReplaySource
from coinbot.model.predictor import Predictor

log = logging.getLogger("run")


def load_config(path: str | None, tf: str | None = None) -> BotConfig:
    cfg = BotConfig()
    data: dict = {}
    if path:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    if tf:
        data["tf"] = tf
    tf = data.get("tf", cfg.tf)
    strategy = MODELS / f"strategy_{tf}.json"
    names = {f.name for f in fields(BotConfig)}
    if strategy.exists():  # parameters chosen by the backtest; the config file can override
        for k, v in json.loads(strategy.read_text(encoding="utf-8")).items():
            if k in names:
                setattr(cfg, k, v)
    for k, v in data.items():
        if k not in names:
            raise SystemExit(f"unknown config key: {k}")
        setattr(cfg, k, v)
    return cfg


def secrets() -> dict:
    s = {k: os.environ.get(k, "") for k in ("BINANCE_API_KEY", "BINANCE_API_SECRET",
                                             "COINONE_ACCESS_TOKEN", "COINONE_SECRET_KEY")}
    p = ROOT / "config" / "secrets.toml"
    if p.exists():
        for k, v in tomllib.loads(p.read_text(encoding="utf-8")).items():
            s.setdefault(k, v)
            if not s[k]:
                s[k] = v
    return s


def build(cfg: BotConfig, allow_live: bool):
    sec = secrets()
    if cfg.exchange == "binance" and cfg.network == "live" and not allow_live:
        raise SystemExit("network=live sends real-money orders: rerun with --live to confirm.")
    if cfg.exchange == "coinone" and not allow_live:
        raise SystemExit("Coinone has no test network: every order is real money. Rerun with --live to confirm.")
    futures = BinanceFutures(sec["BINANCE_API_KEY"], sec["BINANCE_API_SECRET"],
                             mode="live" if cfg.network == "live" else "testnet")
    coinone = Coinone(sec["COINONE_ACCESS_TOKEN"], sec["COINONE_SECRET_KEY"])
    if cfg.exchange == "paper":
        broker = PaperBroker(cash=cfg.paper_equity)
    elif cfg.exchange == "binance":
        if not sec["BINANCE_API_KEY"]:
            raise SystemExit("BINANCE_API_KEY / BINANCE_API_SECRET missing")
        futures.sync_time()
        broker = BinanceFuturesBroker(futures, cfg.exchange_leverage)
    elif cfg.exchange == "coinone":
        if not sec["COINONE_ACCESS_TOKEN"]:
            raise SystemExit("COINONE_ACCESS_TOKEN / COINONE_SECRET_KEY missing")
        broker = CoinoneSpotBroker(coinone)
        cfg.allow_short = False
    else:
        raise SystemExit(f"unknown exchange {cfg.exchange}")
    source = LiveSource(cfg.data, futures=futures, coinone=coinone)
    return broker, source


class PaperPrices:
    """Paper broker on live data: prices come from the candle source."""

    def __init__(self, broker: PaperBroker, source: LiveSource, tf: str):
        self.b, self.src, self.tf = broker, source, tf

    def __getattr__(self, name):
        return getattr(self.b, name)

    def last_price(self, symbol: str) -> float:
        px = self.src.ticker(symbol)
        self.b.set_price(symbol, px)
        return px

    def open(self, symbol, *a, **k):
        self.last_price(symbol)
        return self.b.open(symbol, *a, **k)

    def close(self, symbol, price=None):
        if price is None:
            self.last_price(symbol)
        return self.b.close(symbol, price)


def strategy_warning(tf: str) -> None:
    p = MODELS / f"strategy_{tf}.json"
    if not p.exists():
        log.warning("no %s: using built-in defaults that were never backtested", p)
        return
    h = json.loads(p.read_text(encoding="utf-8")).get("_holdout_2024_2026", {})
    log.info("%s strategy, 2024-26 test: return %+.1f%%, max drawdown %.1f%%, sharpe %.2f, %s trades", tf,
             100 * (h.get("total_return") or 0), 100 * (h.get("max_drawdown") or 0), h.get("sharpe") or 0,
             h.get("trades"))
    stress = ROOT / "data" / f"bt_stress_{tf}.json"
    if stress.exists():
        st = json.loads(stress.read_text(encoding="utf-8")).get("slippage 0.10%/side", {})
        if st.get("total_return", 0) < 0:
            log.warning("%s strategy LOSES money in the backtest once slippage is 0.10%%/side "
                        "(%+.1f%%): use it for paper trading only", tf, 100 * st["total_return"])


def run_live(args) -> None:
    cfg = load_config(args.config, args.tf)
    strategy_warning(cfg.tf)
    broker, source = build(cfg, args.live)
    if isinstance(broker, PaperBroker):
        broker = PaperPrices(broker, source, cfg.tf)
    bot = TradingBot(cfg, broker, source, Predictor(cfg.tf))
    if args.once:
        now = bot.latest_closed_bar(pd.Timestamp.now(tz="UTC"))
        scores = bot.on_bar_close(now)
        print(scores.sort_values("edge").to_string(index=False))
        return
    bot.run_forever()


def replay(args) -> dict:
    """Drive the real bot code bar by bar over archived data with a paper account."""
    cfg = load_config(args.config, args.tf)
    cfg.exchange = "paper"
    if args.symbols:
        cfg.symbols = args.symbols
    cfg.state_dir = str(ROOT / "state" / "replay")
    sd = Path(cfg.state_dir)
    for f in ("bot_state.json", "trades.csv"):
        (sd / f).unlink(missing_ok=True)
    source = ReplaySource(limit=1000)
    broker = PaperBroker(cash=cfg.paper_equity)
    model_dir = Path(args.model_dir) if args.model_dir else MODELS
    bot = TradingBot(cfg, broker, source, Predictor(cfg.tf, model_dir))
    log.info("replay with model trained until %s", bot.predictor.meta.get("trained_until"))
    end = pd.Timestamp(args.end, tz="UTC") if args.end else None
    if end is None:
        from coinbot.data.store import load_bars
        end = load_bars("BTCUSDT", cfg.tf).index[-1] + bot.step
    start = pd.Timestamp(args.start, tz="UTC") if args.start else end - pd.Timedelta(days=args.days)
    times = pd.date_range(start, end, freq=bot.step)
    equity = []
    for now in times:
        source.refresh(now)
        quotes = {}
        for s in set(bot.universe(now)) | set(bot.state["positions"]):
            try:
                b = source.bars(s, cfg.tf)
            except FileNotFoundError:
                continue
            if len(b) and b.index[-1] + bot.step == now:
                last = b.iloc[-1]
                broker.set_price(s, float(last.close))
                quotes[s] = (float(last.open), float(last.high), float(last.low), float(last.close))
        bot.check_stops(now, quotes)          # the bar that just closed may have hit a stop
        bot.on_bar_close(now)                  # then time exits and new entries at the close
        settlements = max(bot.step // pd.Timedelta(hours=8), 1)   # 1d bar = 3 funding settlements
        if bot.step >= pd.Timedelta(hours=8) or now.hour % 8 == 0:
            for s in list(broker.pos):
                fr = source.funding(s)
                rate = float(fr.iloc[-1]) if fr is not None and len(fr) else 0.0001
                broker.apply_funding(s, rate * settlements)
        equity.append((now, broker.equity()))
    eq = pd.Series(dict(equity))
    trades = pd.read_csv(sd / "trades.csv") if (sd / "trades.csv").exists() else pd.DataFrame()
    closes = trades[trades.action == "close"] if len(trades) else trades
    res = {"start": str(start), "end": str(end), "bars": len(times),
           "symbols": cfg.symbols if cfg.symbols != "auto" else f"auto (top {cfg.universe_size}, last: {bot.state.get('universe', [])[:10]}...)",
           "final_equity": float(eq.iloc[-1]), "return": float(eq.iloc[-1] / cfg.paper_equity - 1),
           "max_drawdown": float((eq / eq.cummax() - 1).min()), "opened": int((trades.action == "open").sum()) if len(trades) else 0,
           "closed": int(len(closes)), "wins": int((closes.pnl > 0).sum()) if len(closes) else 0}
    res["model_until"] = str(bot.predictor.meta.get("trained_until"))
    print(json.dumps(res, indent=1))
    eq.to_csv(sd / "equity.csv")
    (ROOT / "data" / f"replay_{cfg.tf}.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="run", choices=["run", "replay"])
    ap.add_argument("--config")
    ap.add_argument("--tf", help="model timeframe (1h/4h/1d); overrides the config file")
    ap.add_argument("--live", action="store_true", help="confirm real-money trading")
    ap.add_argument("--once", action="store_true", help="score the latest bar once and exit")
    ap.add_argument("--days", type=float, default=14)
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--model-dir", help="replay: use a model from this folder (e.g. one trained with --until)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])
    import warnings
    warnings.simplefilter("ignore")
    if args.cmd == "replay":
        replay(args)
    else:
        run_live(args)


if __name__ == "__main__":
    main()
