# Crypto Scalping Bot

## What This Is

A Python-based cryptocurrency scalping bot that trades on Coinbase Advanced Trade. It combines technical indicators (EMA trend, RSI momentum, volume confirmation, order book imbalance) with multi-source news sentiment (RSS feeds, Reddit, CoinGecko trending, Claude AI scoring) to make small, frequent trades with tight take-profit and stop-loss bounds. The bot supports three execution modes: backtesting against historical data, paper trading against real live market prices, and live trading with real money. Hard circuit breakers and a graduation gate prevent live trading until paper-trading performance meets quantitative thresholds.

**Honest disclaimer:** Retail cryptocurrency scalping bots typically lose money over long horizons due to fees, slippage, and competition from faster institutional participants. This bot's design tries to mitigate that through disciplined risk management, but cannot guarantee profitability. Paper trade for at least 30 days and 100 trades before considering any live capital.

---

## Setup

Assume you already have a Coinbase Advanced Trade account with an API key, an Anthropic account, and a Discord webhook URL.

1. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate   # macOS / Linux
   venv\Scripts\activate      # Windows
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure secrets:**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and fill in:
   - `COINBASE_API_KEY_NAME` — format: `organizations/{org_id}/apiKeys/{key_id}`
   - `COINBASE_PRIVATE_KEY` — your EC private key (keep the newlines as `\n`)
   - `ANTHROPIC_API_KEY` — your Anthropic API key
   - `DISCORD_WEBHOOK_URL` — your Discord webhook URL
   - `MODE` — set to `paper` to start

4. **Review `config.yaml`** for strategy parameters. All values have sensible defaults.

5. **Run tests:**
   ```bash
   pytest tests/
   ```

---

## The Three Modes

### `backtest`
Replays historical 1-minute candles from Coinbase's REST API through the same signal and risk logic as live trading. Uses the next bar's open as the entry price to avoid lookahead bias. **News sentiment is not included in backtest** — sentiment is treated as neutral (0.0) and no high-impact events are flagged. Backtest is useful for parameter validation, not for proving the news layer adds value.

### `paper`
Connects to Coinbase WebSocket for real live prices. Orders are filled internally by the `PaperExchange` simulator — no real orders are sent. Fills happen only when the real market crosses your limit price. Fees are charged, and stop-loss slippage is modeled. All trades are logged to SQLite. Paper trading is the required path before live trading.

### `live`
Places real orders on Coinbase with real money. Only available after the graduation gate is cleared. See graduation criteria below.

---

## Graduation Criteria

Before live trading is unlocked, your paper trading history must satisfy **all** of the following:

| Criterion | Threshold |
|---|---|
| Days elapsed (first → last trade) | ≥ 30 days |
| Completed paper trades | ≥ 100 |
| Sharpe ratio (annualized) | > 1.5 |
| Maximum drawdown | < 5% |
| Win rate | > 45% |
| Profit factor | > 1.3 |

The bot checks these every time `--mode live` is invoked. If any criterion fails, the bot prints a report and exits with code 1. There is no CLI flag to bypass this check — if you want to override it, you must edit `src/graduation.py` directly. That friction is intentional.

---

## Commands

```bash
# Backtest on the 60 days ending today
python run.py --mode backtest --days 60

# Backtest on a specific historical window (30 days ending 2025-12-01)
python run.py --mode backtest --days 30 --start 2025-12-01

# Start paper trading (uses symbols from config.yaml)
python run.py --mode paper

# Start live trading (blocked until graduation criteria are met)
python run.py --mode live

# Print current paper-trading metrics and graduation status
python run.py --report
```

---

## Daily Routine

1. Check `python run.py --report` to see how your paper trading is progressing.
2. Review Discord notifications for any circuit breaker trips or error alerts.
3. Check `data/trades.db` with a SQLite viewer if you want to inspect individual trades.
4. If the daily loss circuit breaker fires (realized loss > 2% of starting equity), the bot halts automatically for 24 hours. Do not restart it early.
5. After 30+ days and 100+ paper trades, check graduation status. If graduated and you want to try live trading, start with minimum position sizing and monitor closely.

**When to halt manually:**
- Exchange is experiencing known issues or maintenance
- You see Discord error alerts that repeat across multiple trades
- You notice the bot entering positions in obvious bad-news environments (suggests the news feed is down)

---

## Known Limitations

1. **No Coinbase sandbox.** Coinbase Advanced Trade does not offer a real paper trading sandbox. Paper mode uses internal simulation against real live prices — fills, fees, and slippage are modeled but not exchange-verified.

2. **Slippage is modeled, not exact.** Stop-loss gap fills use a `limit_price * 0.998` slippage factor. Real slippage on flash crashes can be much worse.

3. **Backtest excludes news sentiment.** The backtest mode treats sentiment as neutral (0.0). This means backtest performance will differ from paper/live performance whenever news plays a role in signal filtering.

4. **WebSocket disconnects.** On network outage, the bot reconnects with exponential backoff. Any ticks missed during the outage are lost — candle state may be stale for up to `reconnect_delay` seconds. The bot will not trade until state is rebuilt.

5. **Fee tier assumption.** `config.yaml` defaults to 0.4% maker / 0.6% taker, which is the worst Coinbase fee tier (0). If you have a better fee tier from higher trading volume, update these values.

6. **One position at a time.** The bot manages at most one open position across all symbols. This is by design to limit risk, but it means opportunities on other symbols are missed while a trade is active.

---

## Risk Warning

> This is software for educational and personal experimentation. Crypto trading involves substantial risk including total loss of capital. Past performance (including paper trading) does not predict future results. The graduation gate raises the bar before risking real money but does not guarantee live profitability — paper trading does not reproduce real-world slippage on stop-outs, exchange outages, flash crashes, or front-running by faster participants. Start with money you can afford to lose. Never disable the circuit breakers. Never grant the API key withdrawal permissions.

## License

[MIT](LICENSE)
