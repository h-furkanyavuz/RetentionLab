"""Build data/processed/hooks_model_table.csv and dataset_inventory.json.

Usage:
    python -m scripts.prepare_data
"""
from __future__ import annotations

import json

from src import config
from src.data.build_dataset import build_model_table, write_outputs


def main() -> None:
    result = build_model_table()
    write_outputs(result)
    inv = result.inventory
    print(f"Wrote {config.MODEL_TABLE_FILE}")
    print(json.dumps({k: inv[k] for k in [
        "videos_by_dataset", "hooks_usable_by_dataset", "empty_hook_text", "ai_no_verbal_gap",
        "classification_rows", "classification_label_source", "classification_exclusions",
        "regression_rows", "regression_exclusions", "validation_status", "split_group_sources",
    ]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
