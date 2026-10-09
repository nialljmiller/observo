#!/usr/bin/env python3
"""Isolated SpeciesNet inference entry point for the wildlife pipeline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from speciesnet import DEFAULT_MODEL
from speciesnet.multiprocessing import SpeciesNet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("images", nargs="+")
    args = parser.parse_args()

    model = SpeciesNet(DEFAULT_MODEL, geofence=True)
    predictions = model.predict(
        filepaths=args.images,
        country="USA",
        admin1_region=os.environ.get("WEATHER_STATION_ADMIN1") or None,
        run_mode="multi_thread",
        batch_size=8,
        progress_bars=False,
    )
    if predictions is None:
        raise RuntimeError("SpeciesNet returned no predictions")

    output = Path(args.output)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(predictions, allow_nan=False), encoding="utf-8")
    os.replace(temporary, output)
    # SpeciesNet's worker pools may leave non-daemon helper threads alive after
    # all results have been written.  This process is intentionally a one-shot
    # isolation boundary, so exit without waiting on those idle workers.
    os._exit(0)


if __name__ == "__main__":
    main()
