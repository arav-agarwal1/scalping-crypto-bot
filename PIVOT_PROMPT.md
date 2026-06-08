# Strategy Pivot: DCA + Grid + Sentiment Circuit Breakers

## Context

The existing scalping strategy in this codebase is structurally unprofitable at Coinbase tier-0 fees (1% round-trip vs 0.4-1.5% TP targets). The previous backtest confirmed this: 0% win rate at original params, 25% win rate at retuned params with a 1:3.8 loss-to-win ratio. We're pivoting to a strategy that doesn't fight fees: **Dollar-Cost Averaging plus Grid Trading, with the existing news/sentiment layer repurposed as a circuit breaker against regime-change events.**

This is an **additive change**, not a rebuild. Keep existing modules unless explicitly told to modify them. Do not delete the old scalping signal logic — comment it out or move it to `src/legacy/` so we can reference it later.

## Strategy Specification

### Allocation Split

The user's equity is divided between two independent sub-strategies running concurrently:

- **DCA sub-strategy**: 60% of total equity. Default ticker BTC-USD.
- **Grid sub-strategy**: 40% of total equity. Default ticker ETH-USD.

These are tracked as separate "books" in the ledger — every trade row records which sub-strategy it belongs to.

### DCA Sub-Strategy

Behavior:
- Every `dca_interval_hours` (default 6), place a market buy of `dca_dollar_amount` (default $25) of the configured ticker.
- Never sells automatically. Position is held until manual exit.
- Tracks running average cost basis.
- Reports unrealized PnL based on current market price.

Sentiment gating:
- Before each scheduled buy, check `news_feed.get_sentiment_score(symbol, lookback_minutes=60)`.
- If sentiment score < -0.3, skip this interval's buy and log "DCA paused — bearish sentiment."
- If `news_feed.has_high_impact_news(symbol, lookback_minutes=60)`, skip this interval's buy and log "DCA paused — high-impact news."
- After 4 consecutive hours of cleared sentiment, resume automatically.
- Send Discord alert when DCA pauses and when it resumes.

### Grid Sub-Strategy

Behavior:
- Operates a buy/sell grid on the configured ticker within a dynamically-set price range.
- Range is recalibrated daily at UTC 00:00 using the `range_calibrator` module.
- Grid has `grid_levels` (default 20) total levels, evenly split above and below current price.
- Spacing between levels is `grid_spacing_pct` (default 0.015 = 1.5%).
- Each level holds `grid_per_level_dollars = (grid_allocation_equity / grid_levels)`.

Order placement:
- On startup or recalibration: place `grid_levels/2` limit buys below current price at each grid level, and `grid_levels/2` limit sells above (only if you have inventory from prior fills).
- When a buy at level N fills: immediately place a sell at level N+1 for the same base size, sized to capture the spread minus fees.
- When a sell at level N fills: immediately place a buy at level N-1 for the same dollar amount.

Sentiment gating:
- Before placing any new BUY order (initial setup or post-sell rebalance), check sentiment.
- If sentiment score < -0.3 or high-impact news flagged: do not place the buy. Existing sell orders remain active (you still want to take profits if price rises).
- Resume buys after 4 hours of cleared sentiment.
- This creates an asymmetric defense: bad news stops accumulation but allows distribution.

### Range Calibrator (`range_calibrator.py`)

Computes the grid range each UTC midnight:
- Pull last 20 days of daily candles via the exchange.
- Compute 20-day Bollinger Bands with 2 std dev.
- Grid upper bound = BB upper. Grid lower bound = BB lower.
- If current price is outside the BB envelope, recenter the grid on current price with the same total width.
- Store the calibration in the ledger as a new `grid_calibrations` table with timestamp, upper, lower, mid_price.
- If the new range overlaps with the old range, migrate existing orders to nearest new levels. If the new range is fully disjoint (e.g., big breakout), cancel all open buys and place fresh ones; existing sells stay active.

### Risk Module Adjustments

The existing `RiskManager` was built for single-position scalping. For DCA+Grid, modify it:

- Remove the "max one concurrent position" constraint — grids have many.
- Replace `max_trades_per_day` with `max_grid_buys_per_day` (default 30) — counts only grid buys, not DCA or grid sells.
- Replace the daily loss circuit breaker with a **total drawdown circuit breaker**: if cumulative unrealized + realized PnL is more than 20% below the all-time peak equity, halt all new buys (DCA and grid). Sells continue. This protects against catastrophic accumulation.
- Add a per-ticker exposure cap: total position value in any single ticker cannot exceed 80% of that sub-strategy's allocation. Prevents grid from going 100% allocated near the bottom.

### Graduation Criteria (New)

The old graduation gate was built around win rate and Sharpe, which don't make sense for DCA+Grid. Replace `graduation.py` checks with:

- At least 30 days of paper trading
- At least 50 completed grid round trips (buy + matching sell both filled)
- At least 100 DCA buys executed
- Max drawdown < 15%
- No single drawdown event > 25%
- Total return after fees > 0% (just barely positive is acceptable — DCA's value is long-term)
- News-feed health > 95% uptime during the 30-day window

Save reports to `data/graduation_metrics.json` with the same locking behavior — `--mode live` is blocked unless all criteria pass.

## Config Changes

Add to `config.yaml`:

```yaml
strategy:
  mode: "dca_grid"  # or "scalping" to use the legacy code
  
  dca:
    enabled: true
    symbol: "BTC-USD"
    allocation_pct: 0.60
    interval_hours: 6
    dollar_amount: 25.0
    sentiment_pause_threshold: -0.3
    sentiment_lookback_minutes: 60
    resume_after_clear_hours: 4
  
  grid:
    enabled: true
    symbol: "ETH-USD"
    allocation_pct: 0.40
    levels: 20
    spacing_pct: 0.015
    bb_period_days: 20
    bb_std: 2.0
    recalibration_hour_utc: 0
    sentiment_pause_threshold: -0.3
    sentiment_lookback_minutes: 60
    resume_after_clear_hours: 4
  
  risk:
    total_drawdown_halt_pct: 0.20
    max_grid_buys_per_day: 30
    per_ticker_exposure_cap_pct: 0.80
```

Add corresponding fields to the `Config` dataclass in `src/config.py`.

## New Modules to Build

### `src/dca_strategy.py`

Class `DCAStrategy`:
- `__init__(self, config, exchange, news_feed, ledger, notifier)`
- `async run(self)` — main loop, schedules buys at the configured interval
- `async _execute_buy(self)` — handles one scheduled buy, including sentiment check
- `_is_sentiment_clear(self)` — returns (bool, reason)
- `get_position_summary(self)` — returns dict with total invested, avg cost, current value, unrealized PnL

### `src/grid_strategy.py`

Class `GridStrategy`:
- `__init__(self, config, exchange, news_feed, ledger, notifier, range_calibrator)`
- `async run(self)` — main loop, monitors open orders and reacts to fills
- `async setup_grid(self, lower, upper, current_price)` — places initial orders
- `async handle_buy_fill(self, order)` — places paired sell
- `async handle_sell_fill(self, order)` — places paired buy if sentiment clear
- `async recalibrate(self)` — called at UTC midnight
- `_is_sentiment_clear(self)` — returns (bool, reason)
- `get_grid_state(self)` — returns dict with active orders, completed cycles, realized PnL

### `src/range_calibrator.py`

Function `compute_grid_range(symbol, exchange, days=20, num_std=2.0)`:
- Fetches last `days` of daily candles
- Computes mean and std of close prices
- Returns dict: `{upper, lower, mid, computed_at}`
- Has unit tests with known input/output

## Modules to Modify

### `src/signals.py`

The old `should_enter_long` is no longer the coordinator. Add new functions:

- `should_dca_buy(symbol, news_feed, last_pause_time)` — returns (bool, reason)
- `should_grid_buy(symbol, news_feed, last_pause_time)` — returns (bool, reason)
- `should_halt_all(equity, peak_equity, news_feed)` — returns (bool, reason)

Move the old `should_enter_long` and `should_exit_early` to `src/legacy/scalping_signals.py`. Add a header comment in that file explaining when and why it was retired.

### `src/executor.py`

Make this strategy-agnostic. It now takes an order request from either DCA or Grid and routes through the same place/poll/fill/ledger pipeline. The OCO trailing-stop logic only applies to scalping — gate it behind a strategy flag.

Specifically:
- `place_market_buy(symbol, dollar_amount)` — for DCA
- `place_grid_buy(symbol, base_size, limit_price, level)` — for grid, stores level metadata in ledger
- `place_grid_sell(symbol, base_size, limit_price, level)`
- Remove the assumption that every buy must have a paired stop-loss. DCA has no stop. Grid uses other grid levels as implicit stops.

### `src/risk.py`

Per the spec above:
- Remove single-position constraint
- Replace `max_trades_per_day` with `max_grid_buys_per_day`
- Replace daily-loss circuit breaker with total-drawdown circuit breaker
- Add per-ticker exposure cap helper

Keep the cooldown-after-loss logic but make it grid-only (DCA shouldn't pause after a paper loss since DCA "losses" are unrealized).

### `src/ledger.py`

Add columns to the `trades` table:
- `strategy` TEXT — "dca", "grid", or "scalping"
- `grid_level` INTEGER NULL — grid level if applicable
- `paired_order_id` TEXT NULL — for grid, the corresponding buy or sell

Add a new table:

```sql
CREATE TABLE IF NOT EXISTS grid_calibrations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    computed_at TIMESTAMP,
    lower_bound REAL,
    upper_bound REAL,
    mid_price REAL,
    levels INTEGER,
    spacing_pct REAL
);
```

Use SQL `ALTER TABLE` migrations — preserve any existing data in the ledger.

### `src/metrics.py`

Add functions:
- `grid_cycle_count(trades)` — count of buy-sell pairs that both filled
- `dca_summary(trades, current_price)` — total invested, avg cost, current value, unrealized PnL
- `peak_equity(equity_history)` — for drawdown calc
- `current_drawdown_from_peak(equity_history)`

Keep existing metrics functions but mark which apply to which strategy in docstrings.

### `src/graduation.py`

Implement the new criteria listed in the strategy spec. The function signature stays the same: `check_graduation_metrics(ledger)` returns `(is_graduated, report_dict)`.

### `src/backtest.py`

This needs the most work. The replay engine has to simulate:
- DCA: trigger buys at the interval regardless of price movement, apply fees
- Grid: maintain a set of pending limit orders, check each candle's high/low against them for fills, place paired orders on fill
- Sentiment: since backtest doesn't have historical news, simulate sentiment as neutral (0.0) with optional random shocks. Document this clearly — backtest cannot validate the sentiment layer, only the underlying mechanics.

Output table should show:
- DCA total invested, ending position value, unrealized PnL %
- Grid cycles completed, gross realized PnL, fees paid, net realized PnL
- Combined: starting equity, ending equity, max drawdown, total return %

### `src/run.py`

Restructure the main loop to run two concurrent strategy coroutines:

```python
async def run_trading_loop(config, ledger):
    data_feed = DataFeed(config)
    news_feed = NewsFeed(config)
    exchange = build_exchange(config)
    risk_manager = RiskManager(config)
    notifier = Notifier(config)
    
    await data_feed.connect()
    news_feed.start()
    
    strategies = []
    if config.strategy.dca.enabled:
        dca = DCAStrategy(config, exchange, news_feed, ledger, notifier)
        strategies.append(dca.run())
    if config.strategy.grid.enabled:
        calibrator = RangeCalibrator(config, exchange)
        grid = GridStrategy(config, exchange, news_feed, ledger, notifier, calibrator)
        strategies.append(grid.run())
    
    # Run them concurrently. SIGINT cancels both gracefully.
    await asyncio.gather(*strategies)
```

Preserve the existing graduation gate, `--report`, `--mode` flags.

## Testing Requirements

Add to `tests/`:

- `test_range_calibrator.py` — given known candles, range is computed correctly
- `test_dca_strategy.py` — sentiment pause works, resume timer works, position averaging is correct
- `test_grid_strategy.py` — buy fill triggers correct sell placement, recalibration migrates orders properly
- `test_risk_dca_grid.py` — total drawdown halt fires at exactly -20%, per-ticker cap enforced
- `test_graduation_dca_grid.py` — new criteria gate correctly

Keep all existing tests passing. The old scalping tests still apply to the legacy code.

## Build Order

1. `config.py` updates and `config.yaml` updates
2. `ledger.py` schema migration
3. `range_calibrator.py` + tests
4. Move old scalping signals to `src/legacy/`
5. New `signals.py` with the three coordinator functions
6. `risk.py` updates + tests
7. `dca_strategy.py` + tests
8. `grid_strategy.py` + tests
9. `executor.py` refactor
10. `metrics.py` additions
11. `graduation.py` rewrite + tests
12. `backtest.py` rewrite to handle both strategies
13. `run.py` restructure
14. `README.md` update — new strategy section, new graduation criteria, new commands
15. Final checklist: run the backtest with `python run.py --mode backtest --days 60`, verify it shows separate DCA and Grid metrics, verify total return is computed correctly, verify the simulated trades appear in the ledger with correct `strategy` column values.

## Style Reminders

Same as before:
- Verbose readable Python
- No `+=`, `*=`, `-=` — write `x = x + 1`
- No ternaries — full if/else
- Boolean flags on their own line before conditionals
- Explicit imports
- Type hints everywhere
- Docstrings on public functions and classes
- Helper methods for logic blocks > 15 lines

When done, print a summary of what was built, any decisions you made that weren't in this spec, and the exact commands to run for the new backtest.
