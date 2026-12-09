# Coinone frequent-trading study (written before running the scan)
- Venue costs: fee 0 (Coinone KRW promo), slippage 2bp/side (tick 10,000 KRW = 1.5bp spread), stop extra 2bp, no funding.
- Scan: BTCUSDT 1m archive, 44 timeframes x 494 rules, as before.
- Select: long-only rules (--sides long), min trades 60, min Sharpe 0.6, min net 6bp/trade (unchanged margin),
  5/7 positive years, 55% positive months; 5 timeframes by 2024.01-2025.06 as before.
- Portfolio: spot, total exposure <= 1x. Risk grid chosen on 2017-2023 by CAGR (profit first) with
  worst day >= -3% and max drawdown >= -15% (looser than the futures 2%/10%).
- Report: 2025.07+ untouched; stress slippage x2 and fee 0.05%; reprice the same trades with Coinone KRW 1m prices.
