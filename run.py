#!/usr/bin/env python3
"""
run.py — MLOps batch job for computing a rolling-mean-based trading signal.

Usage:
    python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file):
    """Set up logging to both file and console."""
    logger = logging.getLogger("mlops")
    logger.setLevel(logging.DEBUG)
    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # file handler (debug-level, captures everything)
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # console handler (info-level only)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger


def load_config(path, logger):
    """Parse and validate config.yaml. Raises on missing keys or bad types."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config file is empty or not a valid YAML mapping")

    # check required keys
    for key in ("seed", "window", "version"):
        if key not in cfg:
            raise ValueError(f"Missing required config key: '{key}'")

    if not isinstance(cfg["seed"], int):
        raise ValueError(f"'seed' must be int, got {type(cfg['seed']).__name__}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"'window' must be a positive int, got {cfg['window']}")
    if not isinstance(cfg["version"], str):
        raise ValueError(f"'version' must be str, got {type(cfg['version']).__name__}")

    logger.info("Config loaded — seed=%d, window=%d, version=%s",
                cfg["seed"], cfg["window"], cfg["version"])
    return cfg


def load_data(path, logger):
    """Read CSV and validate it has the required 'close' column."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise ValueError("CSV file is empty (0 bytes)")
    except pd.errors.ParserError as e:
        raise ValueError(f"Invalid CSV format: {e}")
    except Exception as e:
        raise ValueError(f"Could not read CSV: {e}")

    if df.empty:
        raise ValueError("CSV loaded but contains 0 rows")
    if "close" not in df.columns:
        raise ValueError(f"Missing 'close' column. Found: {list(df.columns)}")
    if df["close"].isnull().all():
        raise ValueError("'close' column is entirely null")

    logger.info("Loaded %d rows from %s", len(df), path)
    return df


def compute_signal(df, window, logger):
    """
    Compute rolling mean on 'close' and generate binary signal.
    First (window-1) rows will have NaN rolling mean, so signal=0 for those.
    """
    rolling_mean = df["close"].rolling(window=window, min_periods=window).mean()
    logger.info("Computed rolling mean (window=%d), %d leading NaN rows",
                window, rolling_mean.isnull().sum())

    # signal = 1 where close > rolling_mean, 0 otherwise (including NaN rows)
    signal = (df["close"] > rolling_mean).astype(int)
    signal = signal.fillna(0).astype(int)

    logger.info("Signal: %d ones, %d zeros", (signal == 1).sum(), (signal == 0).sum())
    return signal


def write_metrics(path, metrics):
    """Dump metrics dict to JSON file."""
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="MLOps signal-rate batch job")
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--config", required=True, help="Config YAML path")
    parser.add_argument("--output", required=True, help="Output metrics JSON path")
    parser.add_argument("--log-file", required=True, help="Log file path")
    args = parser.parse_args()

    logger = setup_logging(args.log_file)
    logger.info("Job started")

    start = time.time()
    version = "v1"  # fallback if config loading fails

    try:
        # load config
        cfg = load_config(args.config, logger)
        version = cfg["version"]
        seed = cfg["seed"]
        window = cfg["window"]

        # set seed for reproducibility
        np.random.seed(seed)
        logger.info("Set random seed to %d", seed)

        # load and validate data
        df = load_data(args.input, logger)

        # compute signal
        signal = compute_signal(df, window, logger)

        # build metrics
        elapsed = round((time.time() - start) * 1000)
        signal_rate = round(float(signal.mean()), 4)

        metrics = {
            "version": version,
            "rows_processed": len(df),
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": elapsed,
            "seed": seed,
            "status": "success",
        }

        write_metrics(args.output, metrics)
        print(json.dumps(metrics, indent=2))

        logger.info("Metrics: rows=%d, signal_rate=%.4f, latency=%dms",
                     len(df), signal_rate, elapsed)
        logger.info("Job finished successfully")
        return 0

    except Exception as e:
        elapsed = round((time.time() - start) * 1000)
        err_msg = f"{type(e).__name__}: {e}"
        logger.exception("Job failed — %s", err_msg)

        # always write metrics, even on error
        error_metrics = {
            "version": version,
            "status": "error",
            "error_message": err_msg,
        }
        write_metrics(args.output, error_metrics)
        print(json.dumps(error_metrics, indent=2))

        logger.info("Job finished with error (latency=%dms)", elapsed)
        return 1


if __name__ == "__main__":
    sys.exit(main())
