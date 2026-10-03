

## Install Dependencies and Set up env

```bash
python -m pip install -e . && cp .env.example .env
```

After this, populate the .env file with your keys and prefered values.

## Run

```bash
python -m trading_algo
```

## Sample CURL Request

```bash
curl --request POST 'http://localhost:8080?mode=backtest' \
  --header 'Content-Type: application/json' \
  --data '{
    "backtester_args": {
      "start_date": "2026-01-01",
      "end_date": "2026-09-30"
    }
  }'
  ```
