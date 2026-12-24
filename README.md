# Trading Bot

Run Binance spot or USDⓈ-M futures strategies against historical candles
(`backtest`), current market data with simulated orders (`mock`), or an
exchange account (`live`). All three modes need network access to Binance.

## Start locally

Use Python 3.11 or newer. From the project root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
test -f .env || cp .env.example .env
python -m trading_algo
```

The service listens on `http://127.0.0.1:8080`. Keep it private: the API
has no authentication by design. It's meant to be deployed locally and listen 
only to local request. Use one worker because active sessions and their
symbol reservations are process-local. Mock and backtest still need API keys to 
get data from Binance. The binance_credentials parameter, however, is only valid 
in live mode since its purpose is to allow simultaneous trading with multiple subaccounts.

## Run a backtest

In another terminal, send a JSON object to `POST /`. The request waits for
the simulation to finish. This example uses the default futures strategy:

```bash
curl 'http://127.0.0.1:8080/?mode=backtest' \
  -H 'Content-Type: application/json' \
  -d '{"backtester_args":{"start_date":"2026-01-01","end_date":"2026-01-31","initial_balance":160,"fee_bps":2}}'
```

Only closed candles wholly within the range can generate trades. Dates use
UTC and include the end day. Earlier history can initialize indicators.
With only `start_date`, the end is now. `end_date` alone is invalid. With
neither, the fixed range is 2026-08-01 through 2026-09-28. Balance and fees
default to the configured simulation values.

Read `result.summary` for metrics and `result.session` for the session file
path. The HTTP summary excludes `trades` and `equity_curve`. To compare
independent runs, add a top-level `backtest_interval` of `daily`, `weekly`,
`monthly`, or `yearly`. Slices start at the requested date, each with fresh
strategy state and starting balance. Read `result.num_runs` and `result.runs`.

## Start and monitor a session

`POST /` defaults to `mock` when `mode` is omitted. An empty body uses the
request defaults below. This example starts a background spot simulation:

```bash
curl 'http://127.0.0.1:8080/?mode=mock' \
  -H 'Content-Type: application/json' \
  -d '{"symbol":"ETHUSDT","market_type":"spot","leverage":1,"sizing_spec":{"mode":"quote_value","value":50},"BollingerRsiOversoldStrategy":{}}'
```

Open [the dashboard](http://127.0.0.1:8080/session) (`GET /session`, optional
`?bg=light` or `?bg=dark`). A start returns `result.session`. HTTP 409 means
the symbol is already reserved across mock/live modes or the session limit
has been reached. Paused, failed and stopping sessions still count.

**Live trading:** `POST /?mode=live` uses the same request format but can
submit real orders and set futures leverage. Production is the default.
For testnet, set `BINANCE_TESTNET=true`, use matching credentials and restart.
Supply both environment keys or provide `binance_credentials` with exactly
`api_key` and `api_secret` in a live request. The request pair replaces both
keys for that session only. Never commit credentials or log request bodies.

### Cancel a session

**Check the symbol first.** Cancellation stops the loop and attempts to
cancel open orders and close positions. Live cleanup can affect other orders
on that symbol. Omitting `symbol` targets **all** mock and live sessions;
the body is ignored. Stopping the server is not a substitute for cancellation.

```bash
curl -X POST 'http://127.0.0.1:8080/?mode=cancel&symbol=ETHUSDT'
```

No matching session returns HTTP 200. On HTTP 503, inspect
`result.remaining_sessions`, verify exchange state and retry cancellation.

## Request options

| JSON field | Default | Meaning |
| --- | --- | --- |
| `symbol` | `ETHUSDC` | Binance symbol, normalized to uppercase |
| `market_type` | `usdm_futures` | For `spot`, explicitly set `leverage` to `1` |
| `leverage` | `10` | Positive integer |
| `interval` | `15m` | Candle duration, e.g. `1h` or `1d`; use a Binance-supported interval |
| `sizing_spec` | `{"mode":"quote_value","value":800}` | Quote notional, not initial balance |
| `entry_offset` | `0` | Fraction in [0, 1); nonzero requires a limit below the reference for longs or above it for shorts |
| `trailing_stop_loss` | `null` | Optional close-based trailing stop for `SqzMomReversalStrategy` only |
| `exchange_req_max_retries` | `5` | Non-negative retry budget for eligible requests, not permission to replay uncertain orders |

Sizing modes are `quote_value`, `base_qty` (base asset units) and `pct_balance`.
For `pct_balance`, `0.25` and `25` both mean 25%; **`1` means 100%**, not 1%.
Simulated futures balance sizing applies leverage to the selected cash fraction.

For example, `"trailing_stop_loss":{"activation_pct":0.02,"pct_from_high":0.01}`
activates after a 2% favorable move and trails the best close by 1%, independent of leverage. 
The trail replaces the strategy stop while active. Both fractions must be below 1; only activation can be zero.

### Select a strategy

Use one class name as a top-level key with an object of constructor overrides,
for example `"SqzMomReversalStrategy":{"volume_mode":"filter"}`. Omit the
key for the default strategy. Unknown top-level fields are treated as strategy
names. See [the registry](trading_algo/runtime_options.py) for request defaults
and [the strategy classes](trading_algo/strategies/) for individual parameters.

| Key | Signal family |
| --- | --- |
| `SqzMomReversalStrategy` (default) | Squeeze momentum; volume modes `reverse` (default), `filter`, `off` |
| `OpenCloseCrossStrategy` | Open/close moving average crossings |
| `DailyCloseComparisonStrategy` | Completed UTC daily closes |
| `FlawlessVictoryStrategy` | Versioned long-only rules |
| `BollingerRsiStrategy` | Bollinger bands and RSI |
| `VixFixStochasticStrategy` | Vix Fix and stochastic RSI |
| `BollingerRsiOversoldStrategy` | Long-only Bollinger and RSI oversold rules |

Request parameters override registry values, which override class defaults.
For example, the default strategy uses `stop_loss_pct=0.036` through the API
versus `0.045` when constructed directly.

## Configuration and storage

The launcher loads `.env` at startup. Restart after changes. These are the
fallbacks when no environment value is supplied:

| Variable | Fallback | Purpose |
| --- | --- | --- |
| `BINANCE_API_KEY`, `BINANCE_API_SECRET` | Empty | Live credentials |
| `BINANCE_TESTNET` | `false` | Select testnet instead of production endpoints when true |
| `MAX_ACTIVE_TRADING_SESSIONS` | `2` | Positive integer shared by mock and live |
| `REQUEST_TIMEOUT_SECONDS` | `30` | Binance HTTP timeout |
| `MOCK_INITIAL_BALANCE` | `100` | Simulated starting cash; `.env.example` sets `160` |
| `FEE_BPS` | `2` | Simulated fee in basis points (2 = 0.02%) |

`LIVE_PREFER_LIMIT_ORDERS`, `LIVE_LIMIT_ORDER_TIMEOUT_SECONDS` and
`LIVE_ORDER_STATUS_POLL_SECONDS` are parsed for compatibility but do **not**
configure the execution policy in [the orchestrator](trading_algo/execution/orchestrator.py).

Session JSON and per-session SQLite candle caches live under `tmp/` in the
working directory. Event history clears at 3,000 events, including the event
that reaches the threshold. State survives that purge; the event list is not
a permanent audit log.

## Development

[HTTP dispatch](trading_algo/main.py) connects [backtesting](trading_algo/backtesting/)
and [session execution](trading_algo/execution/) to the [exchange adapters](trading_algo/exchange/)
and [storage](trading_algo/storage/). Install optional test tools with
`python -m pip install -e '.[test]'`.
