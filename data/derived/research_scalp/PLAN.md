# Second-level scalping test on Coinone: plan written before any result was seen (2026-12-10)

Question: can a bot that watches the price every second trade Coinone KRW-BTC dozens of times a day
and make money after costs, starting from 1,000,000 KRW?

Only edge a bot without exchange co-location can plausibly have: Coinone follows the world price
(Binance BTCUSDT) a few seconds late. Tick-level Coinone history does not exist publicly (the
chart API stops at 1 minute; the exchange keeps no order-book history), so:

- Leader: Binance BTCUSDT 1-second closes (data.binance.vision), 2024-01 .. 2026-12-08.
- Follower: Coinone KRW-BTC 1-minute bars (the finest history there is), same period.

Signal at each Coinone minute end T, using Binance only up to T-1s (one second to react):
- mom(w): Binance log return over the last w seconds, w in {5, 10, 20, 30, 60}; buy if > theta.
- gap: Binance return over the minute (T-61s .. T-1s) minus Coinone's return over the minute
  (close(T)/close(T-1min)); buy if > theta ("the world moved, Coinone has not yet").
- theta in {3, 5, 8, 12, 20, 30} bp. Long only (spot). One position at a time, whole account.

Fills (conservative):
- Entry = open of the next Coinone minute (the first real trade after T) + 2 bp. Not close(T),
  which can be a stale last trade from before the Binance move (that would invent profit).
  The optimistic close(T) entry is reported only to show how much it would flatter.
- Exit = close(T + h min) - 2 bp, h in {1, 2, 3, 5}.
- Fee 0 % (Coinone's current promotion); stress at 0.02 % and 0.05 % per side.
- A next minute with no Coinone trade has no real entry price: such signals are skipped.

Selection: on 2024-01 .. 2025-06 only, pick (signal, w, theta, h) with the highest total net
return among settings with at least 10 trades a day.
Test: 2025-07 .. 2026-12-08, untouched until the choice is fixed.
Pass bar: in the test, mean net return per trade > 0, at least 10 trades a day, and at least 55 %
of days profitable. Anything less is reported as "does not work".
