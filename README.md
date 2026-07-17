# MLOps Batch Job — Signal Rate

Minimal batch job that reads OHLCV data, computes a rolling mean on `close`, generates a binary signal, and outputs structured metrics + logs.

## How it works

1. Reads `config.yaml` (seed, window size, version)
2. Loads `data.csv` (10k rows of OHLCV data)
3. Computes rolling mean on `close` column
4. Generates signal: `1` if close > rolling mean, else `0`
5. Writes `metrics.json` and `run.log`

The first `window - 1` rows have no rolling mean yet (NaN), so signal defaults to `0` for those rows.

## Running locally

```bash
pip install -r requirements.txt
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

## Docker

```bash
docker build -t mlops-task .
docker run --rm mlops-task
```

Container prints the metrics JSON to stdout and exits with code 0 on success.

## Example output

`metrics.json`:
```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4989,
  "latency_ms": 135,
  "seed": 42,
  "status": "success"
}
```

On error:
```json
{
  "version": "v1",
  "status": "error",
  "error_message": "FileNotFoundError: Input file not found: missing.csv"
}
```

## Files

- `run.py` — main script
- `config.yaml` — job configuration
- `data.csv` — input dataset (10,000 OHLCV rows)
- `requirements.txt` — dependencies
- `Dockerfile` — container setup
- `metrics.json` — sample output
- `run.log` — sample log
