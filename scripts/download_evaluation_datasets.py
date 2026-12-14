"""Download revision-pinned evaluation test splits.

Only the required Parquet files are downloaded.

No model loading, GPU execution, dataset sampling,
or prompt preprocessing is performed.
"""

import argparse
import hashlib
import json
import os
import re

from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs/evaluation.yaml"


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--offline",
        action="store_true",
        help="Verify locally cached files without downloading.",
    )

    args = parser.parse_args()

    config = yaml.safe_load(
        CONFIG_PATH.read_text()
    )

    cache_dir = Path(
        os.environ.get(
            "HF_HUB_CACHE",
            str(ROOT / "cache/huggingface/hub"),
        )
    )

    records = []

    print("===== DATASET ACQUISITION =====")

    print("Offline mode:", args.offline)
    print("Cache:", cache_dir)

    for name, dataset in config["datasets"].items():

        repository = dataset["repository"]

        revision = dataset["revision"]

        filename = dataset["test_file"]

        assert re.fullmatch(
            r"[0-9a-f]{40}",
            revision,
        ), revision

        print(f"\n===== {name.upper()} =====")

        print("Repository:", repository)

        print("Revision:", revision)

        print("Test file:", filename)

        path = Path(
            hf_hub_download(
                repo_id=repository,
                repo_type="dataset",
                revision=revision,
                filename=filename,
                cache_dir=str(cache_dir),
                local_files_only=args.offline,
            )
        )

        assert path.is_file()

        parquet = pq.ParquetFile(path)

        row_count = parquet.metadata.num_rows

        expected = dataset["expected_test_records"]

        assert row_count == expected, (
            name,
            row_count,
            expected,
        )

        digest = sha256(path)

        record = {
            "dataset": name,

            "repository": repository,

            "configuration": dataset["configuration"],

            "split": dataset["split"],

            "revision": revision,

            "test_file": filename,

            "local_path": str(path),

            "file_size_bytes": path.stat().st_size,

            "sha256": digest,

            "num_rows": row_count,

            "columns": parquet.schema_arrow.names,
        }

        records.append(record)

        print("Local path:", path)

        print("File bytes:", path.stat().st_size)

        print("Rows:", row_count)

        print("Columns:", parquet.schema_arrow.names)

        print("SHA256:", digest)

        print("Parquet validation: PASS")

    print("\n===== ACQUISITION SUMMARY =====")

    total_rows = sum(
        row["num_rows"] for row in records
    )

    total_bytes = sum(
        row["file_size_bytes"] for row in records
    )

    for row in records:

        print(
            row["dataset"],
            "| Rows:", row["num_rows"],
            "| MiB:",
            f"{row['file_size_bytes'] / 1024**2:.3f}",
        )

    print("Total source records:", total_rows)

    print(
        "Total source size (MiB):",
        f"{total_bytes / 1024**2:.3f}",
    )

    assert len(records) == 3

    if not args.offline:

        output = (
            ROOT / "data/eval/source_acquisition.json"
        )

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        artifact = {
            "timestamp_utc": (
                datetime.now(timezone.utc).isoformat()
            ),

            "datasets": records,

            "total_records": total_rows,

            "total_bytes": total_bytes,
        }

        with output.open(
            "x",
            encoding="utf-8",
        ) as file:

            json.dump(
                artifact,
                file,
                indent=2,
            )

        print("Acquisition metadata:", output)

    print("\n===== FINAL RESULT =====")

    print("Pinned datasets:", len(records), "/ 3")

    print("Row count validation: PASS")

    print("Parquet validation: PASS")

    print(
        "Offline verification: PASS"
        if args.offline
        else "Dataset acquisition: PASS"
    )

    print("GPU execution: NOT PERFORMED")


if __name__ == "__main__":
    main()
