# Crypto Scalping Bot — Build Specification

## Project Overview

Build a Python-based cryptocurrency scalping bot that trades on Coinbase Advanced Trade. The bot uses technical indicators combined with multi-source news sentiment to make small, frequent trades with tight take-profit and stop-loss bounds. It must support three execution modes — backtest, paper trading (internal simulator over real live data), and live trading — with hard gates between them based on measured performance.

Coding style preferences: verbose and readable over compact, no ternary operators, no shorthand assignment operators (no `*=`, `+=`, etc. — write `x = x + 1`), explicit temp-variable swaps, boolean flags declared on their own lines before conditionals, separate loops for distinct logical operations, helper methods for recursion, descriptive variable names, explicit imports over wildcards. Match this style throughout the entire codebase.

## Non-Negotiable Constraints

These are absolute requirements. Do not relax them under any circumstance.

1. **No real-money trading is possible until paper-trading metrics are met.** Live mode must check a `graduation_metrics.json` file and refuse to start if criteria are not satisfied. Criteria: at least 30 days elapsed between first and last paper trade, at least 100 paper trades, Sharpe ratio > 1.5, max drawdown < 5%, win rate > 45%, profit factor > 1.3.

2. **All secrets in `.env`, never in code.** Use `python-dotenv`. The `.env` file must be listed in `.gitignore`.

3. **Every trade must be logged to SQLite** before the order is sent, with the order ID and result updated after the exchange responds. A crash mid-trade must leave a recoverable trail.

4. **Daily loss circuit breaker.** If realized PnL for the current UTC day drops below -2% of starting equity, the bot halts and refuses to open new positions for 24 hours. Check this before every entry signal.

5. **Position sizing is risk-based, not capital-based.** Position size = (account_equity * risk_per_trade) / stop_distance. Risk per trade is hard-capped at 0.5%.

6. **No leverage. Spot only.** Do not use margin or perpetuals even if the exchange supports them.

7. **One concurrent position max** across all symbols. The bot tracks at most one open position at a time.

## Tech Stack

- Python 3.11+
- `coinbase-advanced-py` (official Coinbase Advanced Trade SDK) — install with `pip install coinbase-advanced-py`
- `pandas`, `numpy` — data handling
- `pandas-ta` — technical indicators (RSI, EMA, Bollinger)
- `aiohttp` — async HTTP for news fetching
- `feedparser` — RSS parsing
- `anthropic` — sentiment scoring via Claude API
- `python-dotenv` — config
- `sqlite3` (stdlib) — trade log
- `pyyaml` — config file
- `pytest`, `pytest-asyncio` — tests
- `rich` — terminal output

Do not pull in heavy frameworks like `freqtrade`, `backtrader`, or `ccxt`. Build from primitives so the user can read every line.

## Project Structure

Create exactly this layout:

```
crypto_scalper/
├── .env.example              # template with placeholder values
├── .gitignore                # excludes .env, *.db, logs/, venv/, __pycache__/
├── README.md                 # setup and operation guide
├── requirements.txt
├── config.yaml               # strategy params, non-secret
├── run.py                    # entry point with --mode and --report flags
├── src/
│   ├── __init__.py
│   ├── config.py             # loads .env and config.yaml
│   ├── exchange.py           # Coinbase wrapper
│   ├── paper_exchange.py     # simulated exchange using real live prices
│   ├── data_feed.py          # WebSocket price/orderbook ingestion
│   ├── news_feed.py          # RSS + Reddit + CoinGecko + Claude sentiment
│   ├── indicators.py         # EMA, RSI, volume z-score, OB imbalance
│   ├── signals.py            # entry/exit signal logic
│   ├── risk.py               # position sizing, circuit breakers
│   ├── executor.py           # order placement, OCO simulation
│   ├── ledger.py             # SQLite trade log
│   ├── metrics.py            # Sharpe, drawdown, win rate, profit factor
│   ├── graduation.py         # checks if live trading is unlocked
│   ├── notifier.py           # Discord webhook alerts
│   └── backtest.py           # historical replay engine
├── tests/
│   ├── __init__.py
│   ├── test_indicators.py
│   ├── test_risk.py
│   ├── test_signals.py
│   ├── test_graduation.py
│   └── test_paper_exchange.py
├── data/
│   └── .gitkeep
└── logs/
    └── .gitkeep
```

## Module-by-Module Build Instructions

### `config.py`

Load environment variables and `config.yaml`. Expose a `Config` dataclass with these fields:

- `mode` — one of "backtest", "paper", "live"
- `coinbase_api_key_name`, `coinbase_private_key`
- `anthropic_api_key`
- `discord_webhook_url`
- `symbols` — list, default `["BTC-USD", "ETH-USD"]`
- `risk_per_trade` — float, default 0.005
- `take_profit_pct` — float, default 0.004
- `stop_loss_pct` — float, default 0.0025
- `trailing_activation_pct` — float, default 0.002
- `daily_loss_circuit_breaker` — float, default 0.02
- `max_trades_per_day` — int, default 20
- `cooldown_after_loss_minutes` — int, default 15
- `paper_starting_equity` — float, default 10000.0
- `paper_maker_fee_pct` — float, default 0.004
- `paper_taker_fee_pct` — float, default 0.006

Validation on load:
- If mode is "live", all secrets must be present.
- If mode is "paper", only Anthropic key and Discord webhook are strictly required; Coinbase keys are optional (used only for live market data, can fall back to public endpoints).
- If mode is "backtest", no live keys needed — Anthropic is optional (skip sentiment scoring in backtest mode and treat sentiment as neutral).

### `exchange.py`

Wrap `coinbase-advanced-py` for live trading. The class `CoinbaseExchange` has:

- `__init__(self, config)` — initializes the SDK client with the API key name and private key
- `get_balance(self, currency)` — returns float of available balance
- `get_orderbook(self, symbol, depth=10)` — returns dict with `bids` and `asks` lists of (price, size) tuples
- `get_recent_candles(self, symbol, granularity_seconds, limit)` — returns DataFrame with columns time, open, high, low, close, volume
- `place_limit_buy(self, symbol, base_size, limit_price)` — returns order_id
- `place_limit_sell(self, symbol, base_size, limit_price)` — returns order_id
- `place_stop_limit_sell(self, symbol, base_size, stop_price, limit_price)` — returns order_id
- `cancel_order(self, order_id)` — returns bool
- `get_order(self, order_id)` — returns dict with status, filled_size, average_filled_price, fee

Use the official Coinbase Advanced Trade Python SDK. All methods should retry once on transient network errors and raise on auth errors.

### `paper_exchange.py`

A simulated exchange that uses real live market data (subscribed via the same WebSocket as live mode) but tracks positions internally without sending real orders.

The class `PaperExchange` has the same interface as `CoinbaseExchange` plus:
- Internal `balance` dict (e.g., `{"USD": 10000.0, "BTC": 0.0}`)
- Internal `open_orders` dict keyed by simulated order_id

Order fill simulation:
- `place_limit_buy(symbol, base_size, limit_price)` — stores the order. On every tick from data_feed, check if the live bid has crossed the limit price. If yes, fill at limit_price. Apply maker fee.
- `place_limit_sell` — same logic on the ask side.
- `place_stop_limit_sell` — when live price drops to stop_price, convert to a limit sell at limit_price. If live price gaps through limit_price, fill at the worse of (limit_price * 0.998) and current_price to simulate slippage. Apply taker fee.
- Order IDs are UUIDs prefixed with `PAPER-`.

This makes paper trading meaningfully realistic — fills happen only when the real market crosses the price, fees are charged, and slippage on stop-outs is modeled.

### `data_feed.py`

Async WebSocket client using `coinbase-advanced-py`'s WS client. Subscribes to:
- `ticker` channel for latest trade prices
- `level2` channel for order book depth (top 10 levels per side)
- `candles` channel for 1-minute candles

Maintains in-memory state per symbol:
- Latest tick price
- Last 200 1-minute candles (rolling)
- Top 10 levels of order book

Expose:
- `get_latest_price(symbol)` — float
- `get_candles(symbol)` — DataFrame
- `get_orderbook(symbol)` — dict

On disconnect, exponential backoff reconnect (1s, 2s, 4s, ... max 30s). Log disconnects and reconnects.

This module is used in both live and paper modes.

### `news_feed.py`

Multi-source news ingestion. Four responsibilities:

1. **Poll RSS feeds every 90 seconds.** Use `feedparser`. Default feeds configured in `config.yaml`:
   - `https://www.coindesk.com/arc/outboundfeeds/rss/`
   - `https://www.theblock.co/rss.xml`
   - `https://decrypt.co/feed`
   - `https://cointelegraph.com/rss`
   Deduplicate by URL hash. Store last 200 headlines in memory with timestamp and source.

2. **Poll Reddit every 120 seconds.** No API key needed. Hit `https://www.reddit.com/r/{subreddit}/new.json?limit=25` for each configured subreddit. Default: `["CryptoCurrency", "Bitcoin", "ethereum"]`. Set User-Agent header to `crypto-scalper-bot/1.0` (Reddit blocks default Python UA — this is critical). Track post timestamp, title, upvote count, and number of comments.

3. **Poll CoinGecko trending every 5 minutes.** Hit `https://api.coingecko.com/api/v3/search/trending`. No key needed. Note which symbols appear in trending.

4. **Score sentiment via Claude API.** Batch new headlines (max 10 per call) and send to Claude. Cache scored headlines by SHA-256 hash so the same headline appearing in multiple sources isn't re-scored.

Claude API call setup:
- Model: `claude-sonnet-4-6`
- Max tokens: 1000
- Temperature: 0
- System prompt (use exactly):

```
You are a cryptocurrency news sentiment classifier. For each headline, return a JSON array of objects with fields: "headline" (string, echoed back), "sentiment" (one of: "very_negative", "negative", "neutral", "positive", "very_positive"), "impact" (one of: "low", "medium", "high"), "affected_symbols" (array of ticker symbols mentioned, like ["BTC", "ETH"]). High impact means the news could move price more than 1% in the next hour. Examples of high impact: exchange hacks, SEC enforcement actions, ETF approvals/rejections, major protocol failures, Fed rate decisions affecting risk assets. Return ONLY the JSON array, no other text, no markdown fences.
```

User message: just the JSON-encoded list of headline strings.

Expose methods:
- `get_sentiment_score(symbol, lookback_minutes=15)` — weighted average of sentiment scores from all sources for headlines affecting this symbol's base currency. Map sentiment to numeric: very_negative=-1.0, negative=-0.5, neutral=0.0, positive=0.5, very_positive=1.0. Weight by impact (low=1, medium=2, high=4). Returns -1.0 to +1.0.
- `has_high_impact_news(symbol, lookback_minutes=5)` — returns True if any source flagged high-impact news affecting this symbol's base currency.
- `is_trending(symbol)` — returns True if the symbol's base currency appeared in CoinGecko trending in the last hour. Use as ANTI-signal — skip entries when trending.
- `is_healthy()` — returns True if at least one of the three sources has updated successfully in the last 10 minutes.

Failure mode: if any one source fails, others keep working. Log the failure but don't crash. If `is_healthy()` returns False, the signal logic treats this as "halt new entries" — flying blind on news is unacceptable for this strategy.

### `indicators.py`

Pure functions, no state. Each takes a pandas Series or DataFrame and returns Series or float:

- `ema(prices, period)` — exponential moving average, returns Series
- `rsi(prices, period=14)` — relative strength index, returns Series
- `volume_zscore(volumes, period=20)` — z-score of latest volume vs trailing window mean, returns float
- `bollinger_position(prices, period=20, num_std=2)` — where price sits in the band, 0.0 to 1.0, returns float
- `orderbook_imbalance(bids, asks, depth=5)` — `sum(top_n_bid_sizes) / (sum(top_n_bid_sizes) + sum(top_n_ask_sizes))`, returns float

Each function gets a docstring with the formula. Use `pandas-ta` where possible, otherwise implement from scratch.

Write unit tests in `test_indicators.py`:
- Flat price series: RSI should be 50.0 (or close)
- Monotonically increasing series: RSI should approach 100
- Monotonically decreasing series: RSI should approach 0
- EMA of constant series equals that constant
- Volume z-score: known sequence → known value
- Orderbook imbalance: equal sizes → 0.5; all bids, no asks → 1.0

### `signals.py`

Function `should_enter_long(symbol, data_feed, news_feed)` returns tuple `(bool, reasons_dict)`.

Entry conditions — ALL must be true. Write each as a separate boolean variable on its own line, declared before the final return. Do not chain conditions inline.

Conditions:
1. Latest price > EMA(9) and EMA(9) > EMA(21) — trend up
2. RSI(14) is between 40 and 65 inclusive — momentum but not overbought
3. Volume z-score over last 20 bars > 1.0 — real participation
4. News sentiment score >= 0.0 — not negative
5. No high-impact news in last 5 minutes
6. Symbol is not currently in CoinGecko trending — avoid FOMO entries
7. Order book imbalance > 0.55 — more bids than asks in top 5 levels
8. News feed is healthy

Template:

```python
def should_enter_long(symbol, data_feed, news_feed):
    """Decide whether to open a long position on this symbol.
    
    Returns:
        (entry_signal, reasons): tuple of (bool, dict of condition -> bool)
    """
    candles = data_feed.get_candles(symbol)
    prices = candles["close"]
    volumes = candles["volume"]
    orderbook = data_feed.get_orderbook(symbol)
    
    latest_price = prices.iloc[-1]
    ema_9_series = ema(prices, 9)
    ema_21_series = ema(prices, 21)
    ema_9_value = ema_9_series.iloc[-1]
    ema_21_value = ema_21_series.iloc[-1]
    
    price_above_short_ema = latest_price > ema_9_value
    short_above_long_ema = ema_9_value > ema_21_value
    
    rsi_series = rsi(prices, 14)
    rsi_value = rsi_series.iloc[-1]
    rsi_in_range = rsi_value >= 40.0 and rsi_value <= 65.0
    
    volume_z = volume_zscore(volumes, 20)
    volume_strong = volume_z > 1.0
    
    sentiment_score = news_feed.get_sentiment_score(symbol, lookback_minutes=15)
    sentiment_not_negative = sentiment_score >= 0.0
    
    high_impact_present = news_feed.has_high_impact_news(symbol, lookback_minutes=5)
    no_high_impact_news = not high_impact_present
    
    trending = news_feed.is_trending(symbol)
    not_trending = not trending
    
    imbalance = orderbook_imbalance(orderbook["bids"], orderbook["asks"], depth=5)
    book_favors_buyers = imbalance > 0.55
    
    news_healthy = news_feed.is_healthy()
    
    all_conditions_met = (
        price_above_short_ema
        and short_above_long_ema
        and rsi_in_range
        and volume_strong
        and sentiment_not_negative
        and no_high_impact_news
        and not_trending
        and book_favors_buyers
        and news_healthy
    )
    
    reasons = {
        "price_above_short_ema": price_above_short_ema,
        "short_above_long_ema": short_above_long_ema,
        "rsi_in_range": rsi_in_range,
        "volume_strong": volume_strong,
        "sentiment_not_negative": sentiment_not_negative,
        "no_high_impact_news": no_high_impact_news,
        "not_trending": not_trending,
        "book_favors_buyers": book_favors_buyers,
        "news_healthy": news_healthy,
    }
    
    return all_conditions_met, reasons
```

Also implement `should_exit_early(position, current_price, data_feed, news_feed)` for emergency exits (e.g., sudden trend reversal or high-impact news appearing while position is open).

### `risk.py`

Class `RiskManager` tracks daily state:
- `starting_equity_today` — set at UTC midnight or first run of the day
- `realized_pnl_today` — float
- `trades_today` — int
- `last_loss_time` — datetime or None
- `current_open_positions` — int

Methods:

- `can_open_position(self, current_equity)` — returns `(bool, reason_string)`. Calls each circuit breaker check in turn.
- `calculate_position_size(self, equity, entry_price, stop_price)` — returns size in base currency. Formula: `risk_dollars = equity * 0.005`, `stop_distance = entry_price - stop_price`, `size = risk_dollars / stop_distance`. Round down to exchange's minimum increment.
- `record_trade_open(self)` — increments `trades_today` and `current_open_positions`.
- `record_trade_close(self, pnl)` — adds to `realized_pnl_today`, decrements `current_open_positions`, sets `last_loss_time` if `pnl < 0`.
- `reset_for_new_day(self, equity)` — call at UTC midnight.

Circuit breaker helper methods (each on its own, each returns `(bool, reason)`):

- `_check_daily_loss_breaker(self, current_equity)`
- `_check_max_trades(self)`
- `_check_cooldown(self)`
- `_check_max_concurrent(self)`

### `executor.py`

Class `Executor` handles the order lifecycle. Coinbase Advanced Trade doesn't have native OCO, so simulate it.

Flow for opening a position:
1. Compute entry limit price (current bid + 0.01% offset, or mid-price — choose based on whether you want maker or taker)
2. Call `ledger.insert_trade_open(...)` to write the intent to SQLite
3. Place the entry limit buy order
4. Poll order status every 1 second. If filled, proceed. If not filled within 60 seconds, cancel and abort.
5. Once entry filled, immediately:
   - Place TP limit sell at `entry_price * (1 + take_profit_pct)`
   - Place stop-limit sell at stop_price = `entry_price * (1 - stop_loss_pct)`, limit_price = stop_price * 0.998
6. Poll both orders every 1 second. When one fills, cancel the other.
7. Trailing stop logic: when price reaches `entry_price * (1 + trailing_activation_pct)`, cancel the original stop and place a new one at `entry_price * (1 + 0.0005)` to lock in 0.05% gain.
8. On final exit, update the ledger row with exit price, fees, PnL, and exit reason.
9. Notify Discord on open and close.

Wrap every exchange call in try/except. On unrecoverable errors:
- Attempt to flatten the position with a market sell
- Log the error to ledger as `exit_reason = "error"`
- Send urgent Discord alert
- Halt the bot

### `ledger.py`

SQLite schema:

```sql
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    mode TEXT NOT NULL,
    entry_time TIMESTAMP,
    entry_price REAL,
    entry_order_id TEXT,
    size REAL,
    tp_price REAL,
    sl_price REAL,
    exit_time TIMESTAMP,
    exit_price REAL,
    exit_reason TEXT,
    fees_paid REAL,
    pnl REAL,
    signal_reasons TEXT
);

CREATE TABLE IF NOT EXISTS daily_equity (
    date DATE PRIMARY KEY,
    mode TEXT,
    starting_equity REAL,
    ending_equity REAL,
    realized_pnl REAL,
    trade_count INTEGER
);

CREATE INDEX IF NOT EXISTS idx_trades_mode ON trades(mode);
CREATE INDEX IF NOT EXISTS idx_trades_entry_time ON trades(entry_time);
```

Class `Ledger` methods:
- `insert_trade_open(symbol, mode, entry_time, entry_price, entry_order_id, size, tp_price, sl_price, signal_reasons)` — returns row id
- `update_trade_close(trade_id, exit_time, exit_price, exit_reason, fees_paid, pnl)`
- `record_daily_equity(date, mode, starting_equity, ending_equity, realized_pnl, trade_count)`
- `get_all_trades(mode=None)` — returns list of dicts
- `get_trades_in_range(start, end, mode=None)` — returns list of dicts
- `get_open_trades(mode)` — for crash recovery

### `metrics.py`

Pure functions, each takes a list of trade dicts and returns a number:

- `total_return(trades)` — sum of pnl
- `win_rate(trades)` — wins / total, returns 0.0 if no trades
- `profit_factor(trades)` — `sum(positive_pnls) / abs(sum(negative_pnls))`, returns inf if no losses
- `sharpe_ratio(trades, periods_per_year=365)` — annualized from daily PnL series
- `max_drawdown(trades)` — peak-to-trough on cumulative equity curve, returns as fraction (0.05 = 5%)
- `average_trade_duration_minutes(trades)`
- `summary(trades)` — returns a dict with all of the above plus trade count, first trade time, last trade time

### `graduation.py`

Function `check_graduation_metrics(ledger)` returns `(is_graduated, report_dict)`.

Pulls all paper-mode trades from the ledger. Computes:
- Days elapsed between first and last paper trade
- Trade count
- Sharpe ratio
- Max drawdown
- Win rate
- Profit factor

Compares each against thresholds:
- days_elapsed >= 30
- trade_count >= 100
- sharpe >= 1.5
- max_drawdown <= 0.05
- win_rate >= 0.45
- profit_factor >= 1.3

`is_graduated` is True only if ALL pass. The report_dict shows each criterion with current value, threshold, and pass/fail boolean.

Write the report to `data/graduation_metrics.json` on every call.

In `run.py`, when mode is "live", call this first. If `is_graduated` is False, print the report nicely and `sys.exit(1)`. No CLI flag bypasses this check — if the user wants to override, they must edit `graduation.py` source directly. That friction is intentional.

### `notifier.py`

Discord webhook client. Methods:
- `notify_trade_open(trade)` — blue embed
- `notify_trade_close(trade)` — green if profit, red if loss
- `notify_circuit_breaker(reason)` — yellow
- `notify_error(error_msg)` — red, urgent
- `notify_daily_summary(date, metrics)` — neutral

Use `aiohttp` for non-blocking posts. On webhook failure, log and continue — don't crash the bot.

### `backtest.py`

Class `BacktestEngine` replays historical candles through the same signal/risk/executor logic.

Uses a `MockExchange` similar to `PaperExchange` but operating on a deterministic historical candle stream rather than live WebSocket data.

Flow:
1. Load historical candles from Coinbase REST API (granularity 60s, configurable lookback in days)
2. For each bar in order:
   a. Update mock data_feed with the new bar
   b. Call should_enter_long
   c. If signal, simulate execution with the next bar's open as entry price (avoid lookahead bias)
   d. For open positions, check if high crossed TP or low crossed SL — handle TP-then-SL ambiguity by using conservative pessimistic fill (SL wins if same bar)
   e. Apply fees on every fill
3. After full replay, compute metrics and print summary table with `rich`

Backtest mode skips news (sentiment is treated as neutral 0.0 and high_impact is always False). Document this limitation in the README — backtest is for parameter validation, not for proving the news layer adds value.

### `run.py`

Entry point. Argparse:
- `--mode {backtest, paper, live}` — overrides MODE in .env
- `--symbol` — override symbols list (comma-separated)
- `--days N` — for backtest, lookback period
- `--report` — print current metrics and graduation status without trading

Main flow:

```python
def main():
    args = parse_args()
    config = load_config(args)
    ledger = Ledger("data/trades.db")
    
    if args.report:
        print_report(ledger, config)
        return
    
    if config.mode == "live":
        is_graduated, report = check_graduation_metrics(ledger)
        if not is_graduated:
            print_graduation_report(report)
            print("
Live trading is locked until paper-trading criteria are met.")
            print("Run with --mode paper to continue paper trading.")
            sys.exit(1)
    
    if config.mode == "backtest":
        run_backtest(config, ledger)
        return
    
    # paper or live
    asyncio.run(run_trading_loop(config, ledger))
```

The trading loop:
1. Connect data_feed (WebSocket)
2. Start news_feed background tasks
3. Initialize exchange (CoinbaseExchange for live, PaperExchange for paper)
4. Initialize risk_manager and executor
5. Main async loop: every 5 seconds, for each symbol:
   - Check `risk_manager.can_open_position(equity)` — if blocked, log reason and skip
   - Check `should_enter_long(symbol, data_feed, news_feed)` — if True and no current position, hand off to executor
6. Concurrently, monitor any open position via executor's polling
7. At UTC midnight, call `risk_manager.reset_for_new_day(equity)` and `ledger.record_daily_equity(...)`
8. On SIGINT: flatten all positions, close WebSockets, write final daily equity, exit cleanly

## README Contents

Generate a README covering:

1. **What this is** — one paragraph honest description including the statement that retail crypto scalping bots typically lose money over long horizons due to fees, and this bot's design tries to mitigate that but cannot guarantee profitability.

2. **Setup** — assume the user has already created accounts and has API keys. Walk through:
   - `python -m venv venv` and activation
   - `pip install -r requirements.txt`
   - Copy `.env.example` to `.env` and fill in values
   - Run tests: `pytest tests/`

3. **The three modes**:
   - `backtest` — historical replay, parameter tuning
   - `paper` — live market data, simulated fills, no real money
   - `live` — real orders, real money, only available after graduation

4. **Graduation criteria** — exact thresholds spelled out.

5. **Commands**:
   - `python run.py --mode backtest --days 60`
   - `python run.py --mode paper`
   - `python run.py --mode live`
   - `python run.py --report`

6. **Daily routine** — what to check, when to halt manually.

7. **Known limitations**:
   - Coinbase has no real sandbox; paper mode uses internal simulation against real prices
   - Slippage modeled but real slippage may differ
   - Backtest does not include news sentiment (real paper trading does)
   - WebSocket disconnects can miss ticks; bot reconnects but state during outage is uncertain
   - The bot assumes Coinbase fee tier 0 (worst case); update `config.yaml` if you have better rates

8. **Risk warning section** (use this exact wording):

> This is software for educational and personal experimentation. Crypto trading involves substantial risk including total loss of capital. Past performance (including paper trading) does not predict future results. The graduation gate raises the bar before risking real money but does not guarantee live profitability — paper trading does not reproduce real-world slippage on stop-outs, exchange outages, flash crashes, or front-running by faster participants. Start with money you can afford to lose. Never disable the circuit breakers. Never grant the API key withdrawal permissions.

## Testing Requirements

Write tests that actually validate behavior, not just coverage.

`test_indicators.py`:
- Flat price → RSI ≈ 50
- All-up sequence → RSI > 90
- All-down sequence → RSI < 10
- EMA(constant) = constant
- Volume z-score with hand-computed input/output
- Orderbook imbalance edge cases (empty, one-sided, balanced)

`test_risk.py`:
- Daily loss breaker fires at exactly -2%
- Max trades breaker fires at trade 21
- Cooldown breaker fires 14 minutes after loss, clears at 16
- Position sizing: equity 10000, risk 0.5%, stop 0.25% from entry → size = (10000 * 0.005) / (price * 0.0025)

`test_signals.py`:
- Build a fake data_feed and news_feed
- Synthesize candles satisfying each condition
- Flip one condition at a time, assert signal flips False
- Assert reasons dict matches reality

`test_graduation.py`:
- Empty ledger → not graduated, all checks fail
- Trades just barely meeting criteria → graduated
- Trades just barely failing one criterion → not graduated, with that one flagged

`test_paper_exchange.py`:
- Place limit buy below market → no fill
- Place limit buy above market → fills next tick
- Stop loss triggers on price drop, fills with slippage
- Fees are deducted from balance

## Final Deliverable Checklist

When the build completes, verify:

- [ ] `pytest tests/` passes with no failures
- [ ] `python run.py --mode backtest --days 30 --symbol BTC-USD` completes and prints a metrics table
- [ ] `python run.py --mode paper` starts up, connects to Coinbase WebSocket, starts news feeds, and prints a heartbeat line each cycle
- [ ] `python run.py --mode live` (without graduation) is blocked with a clear report and exit code 1
- [ ] `python run.py --report` prints current paper-mode metrics and graduation status
- [ ] `.env` is in `.gitignore`
- [ ] `.env.example` exists with placeholder values
- [ ] `README.md` is complete with all sections above
- [ ] No `print()` calls for debugging left in production code (use `rich` console or proper logging)
- [ ] At least one full simulated trade cycle has been verified end-to-end (entry → TP or SL → ledger row populated correctly)

## Style Reminders (apply to all code)

- Verbose readable Python. No clever one-liners.
- No compound assignment operators: `x = x + 1`, not `x += 1`. No `*=`, no `-=`, no `/=`.
- No ternary expressions. Always full if/else.
- Boolean flags declared on their own line before the conditional that uses them.
- Helper methods for any logic block exceeding 15 lines.
- Explicit imports: `from typing import List, Optional` — never `from x import *`.
- Type hints on every function signature.
- Docstrings on every public function and class explaining purpose, args, returns.
- Separate loops for distinct logical operations even if it's slightly less efficient.
- Use `pathlib.Path` for paths, not string concatenation.
- Log at INFO level for routine events, WARNING for retries and circuit breakers, ERROR for failures.

## Build Order

Work through modules in this order, running tests after each:

1. `config.py` + `.env.example` + `config.yaml` + `.gitignore` + `requirements.txt`
2. `ledger.py` + verify SQLite schema creates correctly
3. `indicators.py` + `test_indicators.py`
4. `metrics.py`
5. `graduation.py` + `test_graduation.py`
6. `risk.py` + `test_risk.py`
7. `notifier.py`
8. `paper_exchange.py` + `test_paper_exchange.py`
9. `exchange.py`
10. `data_feed.py`
11. `news_feed.py`
12. `signals.py` + `test_signals.py`
13. `executor.py`
14. `backtest.py`
15. `run.py`
16. `README.md`
17. Run final deliverable checklist

When you're done, print a summary of what was built, any decisions you made that weren't covered above, and the exact commands the user should run next.
