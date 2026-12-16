# Crypto Grid + DCA Bot

## What This Is

A Python bot for Coinbase Advanced Trade (spot only, no leverage). The default strategy, selected by `strategy.mode: "dca_grid"` in `config.yaml`, is:

- **Grid trading** on several symbols at once (SOL, AVAX, LINK and ETH by default). Each symbol gets a ladder of limit buy orders below the current price. When a buy fills, a paired limit sell is placed one grid spacing above it. The grid range is calibrated daily from Bollinger Bands on daily candles.
- **Dollar-cost averaging (DCA)**, which is **disabled by default** (`strategy.dca.enabled: false`). When enabled, it buys a fixed dollar amount of one symbol on a fixed interval and never sells automatically.
- **News gating.** Both sub-strategies pause new *buys* when recent news sentiment is bearish or high-impact news is present. Headlines come from RSS feeds, Reddit and CoinGecko trending, and are scored with the Anthropic API. Sells are never gated.

The bot has three execution modes: `backtest` (historical candles), `paper` (real live prices, simulated fills) and `live` (real orders, real money). Live mode is blocked until a graduation check passes (see below).

**Alternate / legacy mode.** The original single-position EMA/RSI scalper is still in the code. It runs if `strategy.mode` in `config.yaml` is set to anything other than `"dca_grid"` (for example `"scalping"`). Its entry logic is retired (`src/legacy/scalping_signals.py` documents that it was structurally unprofitable at Coinbase's top fee tier), and it is not the supported path. See [Legacy scalper mode](#legacy-scalper-mode) below.

**Honest disclaimer:** Grid and DCA strategies do not create edge. A grid earns small gains when price oscillates inside its range, and it accumulates a losing position when price trends down through the whole ladder. Fees (the config defaults to the worst Coinbase tier, 0.4% maker / 0.6% taker) eat much of each grid cycle's gain. Nothing here guarantees profitability.

`BUILD_PROMPT.md` is the original specification used to generate the first version of this project. Its constraints (single position, Sharpe/win-rate graduation, 2% daily breaker, and so on) describe the old scalper and are **historical**; they do not describe the current default behaviour.

---

## Setup

Assumes you have a Coinbase Advanced Trade account with an API key, an Anthropic account, and a Discord webhook URL.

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
   - `MODE` — set to `paper` to start (the `--mode` flag overrides it)

   Paper mode requires the Anthropic key and Discord webhook. Live mode requires all four secrets. Backtest downloads candles through the Coinbase client, so have the Coinbase key set for it as well.

4. **Review `config.yaml`** (see the values below). Grid symbol allocations under `strategy.grid.symbols` must sum to 1.0 or the config fails to load.

5. **Run tests:**
   ```bash
   pytest tests/
   ```

---

## Strategy and Risk Limits (default `dca_grid` mode)

### Grid (enabled)

Values from `config.yaml`:

| Setting | Value | Meaning |
|---|---|---|
| `grid.symbols` | SOL-USD 30%, AVAX-USD 25%, LINK-USD 25%, ETH-USD 20% | Capital split per symbol |
| `grid.levels` | 20 | Full grid size; half of it (10) are buy-side levels below price |
| `grid.spacing_pct` | 1.5% | Gap between levels, and the sell target above each filled buy |
| `grid.bb_period_days` / `bb_std` | 20 days / 2.5 | Bollinger Band range from daily closes |
| `grid.recalibration_hour_utc` | 0 | Range is recomputed daily at this hour |
| `grid.sentiment_pause_threshold` | -0.3 | New buys pause below this sentiment score (60 min lookback), or on high-impact news |
| `grid.resume_after_clear_hours` | 4 | Hours of clear sentiment before buys resume |
| `grid.extension_halt_threshold` | -1.0 | Buys for a symbol halt when price is more than one band-width below the lower band |
| `grid.extension_resume_hours` | 6 | Hours back above the lower band before that symbol's buys resume |

Per-level order size is the symbol's allocation divided by `levels`, computed from `paper_starting_equity` (default 10,000), not from your actual account balance. Sentiment pauses and extension halts are per symbol, and only new buys are blocked; sells keep working. Rebuys after a completed cycle follow the same gates. If price falls through the whole ladder, the bot holds the filled buys until price recovers; there is no automatic exit.

### DCA (disabled by default)

When `strategy.dca.enabled` is set to `true`, the bot buys `dollar_amount` of `dca.symbol` every `interval_hours` (code defaults: $25 of BTC-USD every 6 hours, since `config.yaml` does not set them), with the same sentiment gate. It never sells; you exit manually.

### Risk settings in `config.yaml` (read this carefully)

```yaml
strategy:
  risk:
    total_drawdown_halt_pct: 0.20
    max_grid_buys_per_day: 30
    per_ticker_exposure_cap_pct: 0.80
  grid:
    stop_loss_pct: 0.020
    trailing_activation_pct: 0.010
    trailing_distance_pct: 0.007
```

These values are parsed, and `src/risk.py` has methods for them (`check_total_drawdown_halt`, `can_grid_buy`, `check_per_ticker_exposure`) that are covered by unit tests. **However, as of this version the paper/live DCA+Grid loop (`run_dca_grid_loop` in `run.py`) does not create a `RiskManager` or call any of them, and `grid_strategy.py` does not use the grid `stop_loss_pct` or trailing settings.** In practice, the protections that actually run in the grid loop are:

- the sentiment pause and the per-symbol extension halt (buys only),
- the setup abort if price is more than 5 band-widths outside the calibrated range,
- the graduation gate before live mode.

There is **no enforced total-drawdown halt, daily buy limit, exposure cap or stop-loss** in the running grid/DCA loop. Do not rely on the 20% drawdown value as a safety net until it is wired in.

---

## The Three Modes

### `backtest`
Replays historical candles from Coinbase's REST API (granularity `candle_granularity_seconds`, 300s by default). Sentiment is treated as neutral and no news events are flagged, so the sentiment pauses are never exercised. Fees use `paper_taker_fee_pct`.

In `dca_grid` mode the backtest **simulates only the first grid symbol** in `strategy.grid.symbols` (SOL-USD by default) using that symbol's allocation share of `paper_starting_equity`. It loads DCA candles and simulates DCA only if DCA is enabled. The `--symbol` flag does not affect it. In scalper mode it loops over `symbols`.

### `paper`
Connects to real live prices; orders are filled by the internal `PaperExchange` simulator, and no real orders are sent. Fees are charged using the paper fee settings. Trades are logged to SQLite. Paper trading is the required path before live trading.

### `live`
Places real orders on Coinbase with real money. Only starts if the graduation check passes.

---

## Graduation Criteria

Before live mode starts, the paper-trade history in the local ledger (`data/trades.db`, `mode = 'paper'`) must satisfy every applicable criterion. These are the constants in `src/graduation.py`:

| Criterion | Threshold | Notes |
|---|---|---|
| Days elapsed (first to last paper trade) | >= 30 | `DAYS_ELAPSED_THRESHOLD` |
| Completed grid cycles (buy and sell both filled) | >= 50 | `GRID_CYCLES_THRESHOLD`, counted across all symbols |
| DCA buys | >= 100 | `DCA_BUYS_THRESHOLD`; only checked when `strategy.dca.enabled` is true |
| Max drawdown | <= 15% | `MAX_DRAWDOWN_THRESHOLD`; computed on cumulative realized PnL of closed trades |
| Max single drawdown | <= 25% | `MAX_SINGLE_DRAWDOWN_THRESHOLD`; computed from the `daily_equity` table |
| Total return | >= 0 | `MIN_TOTAL_RETURN`; sum of realized PnL after fees. **Break-even passes.** |
| Calibration success rate (per symbol, last 30 days) | >= 95% | `CALIBRATION_SUCCESS_RATE_THRESHOLD`; symbols with no data are treated as passing |
| News-feed health | not tracked | Always reported as passing; a manual check |

**What this gate is, and is not.** It is a safety speed-bump based on the local paper-trade ledger. It is not proof of profitability. Specifically:

- A strategy that merely breaks even passes the return check.
- Return and drawdown count only *closed* trades. Open grid positions that are underwater (unrealized losses) are not counted.
- The single-drawdown check reads the `daily_equity` table, which the DCA+Grid paper loop does not populate (only the legacy scalper loop writes it). With fewer than two rows the check returns 0% and passes, so it currently offers no protection in `dca_grid` mode.
- Paper fills are simulated and do not reproduce real slippage, outages or queue position.
- The check reads the ledger on your machine; anyone with access can edit it, or edit `src/graduation.py`. There is no CLI flag to bypass it, and that friction is intentional.

Every check writes its result to `data/graduation_metrics.json`. If any criterion fails in live mode, the bot prints a report and exits with code 1.

---

## Commands

All flags come from `run.py`:

| Flag | Meaning |
|---|---|
| `--mode {backtest,paper,live}` | Overrides `MODE` in `.env` |
| `--symbol A,B` | Comma-separated symbols. **Only used by the legacy scalper**; `dca_grid` mode uses `strategy.grid.symbols` and `strategy.dca.symbol` from `config.yaml` |
| `--days N` | Backtest lookback in days (default 30) |
| `--start YYYY-MM-DD` | The **end** date of the backtest window, despite the name. The window covers `--days` days ending on that date. Defaults to today |
| `--report` | Print graduation criteria and status, then exit without trading |

```bash
# Backtest the last 60 days (first grid symbol only in dca_grid mode)
python run.py --mode backtest --days 60

# Backtest the 30 days ending on 2025-12-01
python run.py --mode backtest --days 30 --start 2025-12-01

# Paper trade using config.yaml
python run.py --mode paper

# Print graduation progress
python run.py --report
```

> ## WARNING: LIVE TRADING USES REAL MONEY
>
> ```bash
> python run.py --mode live
> ```
>
> **You can lose all of the money the bot can reach.** Passing the graduation gate does not mean the strategy is profitable. Before running this:
>
> - Use a **dedicated Coinbase portfolio** funded only with money you can afford to lose.
> - Create a **trade-only API key with no withdrawal permission**, scoped to that portfolio.
> - Know that there is **no confirmation prompt and no notional cap**. Once the graduation check passes, the bot starts placing orders immediately.
> - Grid order sizes are derived from `paper_starting_equity` in `config.yaml`, not from your actual balance. Set it to the amount you really intend to risk.
> - The drawdown halt, daily buy limit, exposure cap and grid stop-loss in `config.yaml` are not enforced by the running loop (see above). The shutdown path has no code that cancels open orders or sells holdings, so after stopping the bot, check your Coinbase account yourself.

---

## Files the bot creates

- `data/` — `trades.db` (SQLite ledger of every trade and cycle) and `graduation_metrics.json` (latest graduation report). Git-ignored.
- `logs/` — `scalper.log` (daily-rotating, 30 days kept) and `errors.log` (warnings and above). Git-ignored.

---

## Daily Routine

1. Run `python run.py --report` to see paper-trading progress.
2. Watch Discord notifications. The bot posts grid fill alerts, sentiment pause/resume and extension-halt alerts, errors, and a heartbeat every 6 hours with equity and 24-hour cycle count.
3. Inspect `data/trades.db` with a SQLite viewer if you want individual trades.
4. Check for symbols that are extension-halted or holding deep unrealized losses; the report above does not count them.

**When to halt manually:**
- Exchange is experiencing known issues or maintenance
- Repeating Discord error alerts
- A symbol is in a sustained downtrend and your filled buys are far underwater
- The news feed appears down (sentiment gating then does nothing useful)

---

## Legacy scalper mode

Set `strategy.mode` to something other than `"dca_grid"` to run the original scalper: one position at a time across `symbols`, entries from EMA(21/55) trend, RSI(14) between 40 and 65, volume z-score and order book imbalance, with news filtering. Config values (from `config.yaml`): 0.5% risk per trade, 1.5% take-profit, 0.5% stop-loss, trailing stop from +0.8%, 2% daily loss circuit breaker (24-hour halt), 20 trades per day, 15-minute cooldown after a loss.

Caveats: the entry signals are marked retired in `src/legacy/scalping_signals.py`. The graduation gate is the same DCA+Grid gate described above (50 grid cycles required), so the scalper can never graduate to live mode.

---

## Known Limitations

1. **No Coinbase sandbox.** Paper mode simulates fills, fees and slippage against real prices; none of it is exchange-verified.
2. **Risk limits in `strategy.risk` and grid stop-loss/trailing settings are not wired into the running loop** (see above).
3. **Grid sizing ignores real balance.** Order sizes use `paper_starting_equity`, including in live mode.
4. **Backtest is limited.** It simulates only the first grid symbol, treats sentiment as neutral, and so cannot validate the news gating or multi-symbol behaviour.
5. **Open losses.** Grids accumulate positions in a falling market and never stop out. Graduation metrics ignore unrealized losses.
6. **WebSocket disconnects.** Ticks missed during an outage are lost; the bot reconnects with backoff.
7. **Fee tier assumption.** `config.yaml` defaults to 0.4% maker / 0.6% taker (the worst Coinbase tier). With 1.5% grid spacing, fees consume a large share of each cycle; update the values if your tier is better. Paper/grid accounting charges the taker fee on fills.
8. **Sentiment depends on external services** (RSS, Reddit, CoinGecko, Anthropic). If they fail, gating is weaker.

---

## Risk Warning

> This is software for educational and personal experimentation. Crypto trading involves substantial risk including total loss of capital. Past performance (including paper trading) does not predict future results. The graduation gate is a speed-bump, not evidence of live profitability; paper trading does not reproduce real-world slippage, exchange outages, flash crashes, or faster participants. Start with money you can afford to lose. Never grant the API key withdrawal permissions.

## License

[MIT](LICENSE)
