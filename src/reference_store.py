"""Atomic per-prompt checkpoint storage for target AR references.

This module performs no GPU execution or model loading.
"""

import copy
import fcntl
import hashlib
import json
import os
import tempfile

from contextlib import contextmanager
from pathlib import Path


DATASET_NAMES = (
    "humaneval",
    "gsm8k",
    "cnn_dailymail",
)

SCHEMA_VERSION = 1


def canonical_json(value):

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def json_sha256(value):

    return hashlib.sha256(
        canonical_json(value).encode("utf-8")
    ).hexdigest()


def seal_record(record):
    """Return an independent record with a complete payload checksum."""

    result = copy.deepcopy(record)

    result.pop("record_sha256", None)

    result["record_sha256"] = json_sha256(result)

    return result


def verify_record_checksum(record):
    """Detect accidental modification of reference record fields."""

    payload = dict(record)

    checksum = payload.pop("record_sha256", None)

    if checksum != json_sha256(payload):

        raise ValueError(
            "Reference record checksum mismatch"
        )


def file_sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def atomic_write_json(path, value):
    """Publish a complete new JSON checkpoint without overwrite."""

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:

            temporary_path = Path(file.name)

            json.dump(
                value,
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )

            file.write("\n")

            file.flush()

            os.fsync(file.fileno())

        # A hard link publishes the completed file without
        # replacing an existing destination.
        os.link(
            temporary_path,
            path,
        )

        directory_fd = os.open(
            path.parent,
            os.O_RDONLY | os.O_DIRECTORY,
        )

        try:

            os.fsync(directory_fd)

        finally:

            os.close(directory_fd)

    finally:

        if temporary_path is not None:

            temporary_path.unlink(
                missing_ok=True
            )


def require_equal(actual, expected, field):

    if (
        type(actual) is not type(expected)
        or actual != expected
    ):

        raise ValueError(
            f"Reference {field} mismatch: "
            f"expected {expected!r}, found {actual!r}"
        )


def checkpoint_filename(prompt_id):
    """Use a stable filesystem-safe name derived from prompt identity."""

    if not isinstance(prompt_id, str) or not prompt_id.strip():

        raise ValueError(
            "Prompt ID must be a nonempty string"
        )

    digest = hashlib.sha256(
        prompt_id.encode("utf-8")
    ).hexdigest()

    return f"{digest}.json"


class ReferenceStore:
    """Store validated reference records with immutable identities."""

    def __init__(
        self,
        root,
        experiment_signature,
    ):

        self.root = Path(root)

        self.experiment_signature = (
            copy.deepcopy(experiment_signature)
        )

        self.signature_sha256 = json_sha256(
            self.experiment_signature
        )

        self.signature_path = (
            self.root / "experiment_signature.json"
        )

        self.progress_root = (
            self.root / "progress"
        )

    def initialize(self):

        self.root.mkdir(
            parents=True,
            exist_ok=True,
        )

        expected = {
            "schema_version": SCHEMA_VERSION,

            "experiment_signature":
                self.experiment_signature,

            "experiment_signature_sha256":
                self.signature_sha256,
        }

        try:

            atomic_write_json(
                self.signature_path,
                expected,
            )

        except FileExistsError:

            existing = json.loads(
                self.signature_path.read_text()
            )

            require_equal(
                existing,
                expected,
                "experiment signature",
            )

        for dataset in DATASET_NAMES:

            (
                self.progress_root / dataset
            ).mkdir(
                parents=True,
                exist_ok=True,
            )

    @contextmanager
    def exclusive_writer(self):
        """Prevent simultaneous reference-generation writers.

        The lock file remains on disk, but the operating-system
        lock is released when its owning process exits.
        """

        self.root.mkdir(
            parents=True,
            exist_ok=True,
        )

        lock_path = self.root / ".writer.lock"

        with lock_path.open("a+") as handle:

            try:

                fcntl.flock(
                    handle.fileno(),
                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                )

            except BlockingIOError as error:

                raise RuntimeError(
                    "Another reference writer is active"
                ) from error

            try:

                yield

            finally:

                fcntl.flock(
                    handle.fileno(),
                    fcntl.LOCK_UN,
                )

    def checkpoint_path(
        self,
        dataset,
        prompt_id,
    ):

        if dataset not in DATASET_NAMES:

            raise ValueError(
                f"Unknown reference dataset: {dataset}"
            )

        return (
            self.progress_root
            / dataset
            / checkpoint_filename(prompt_id)
        )

    def validate_record(
        self,
        record,
        expected_identity,
    ):

        verify_record_checksum(record)

        require_equal(
            record["schema_version"],
            SCHEMA_VERSION,
            "schema version",
        )

        require_equal(
            record["experiment_signature_sha256"],
            self.signature_sha256,
            "experiment signature checksum",
        )

        for field in [
            "dataset",
            "prompt_id",
            "source_index",
            "prompt_sha256",
            "input_tokens",
            "input_token_ids_sha256",
        ]:

            require_equal(
                record[field],
                expected_identity[field],
                field,
            )

        require_equal(
            record["method"],
            "autoregressive",
            "generation method",
        )

        ids = record["generated_token_ids"]

        if (
            not isinstance(ids, list)
            or not ids
            or any(
                type(token) is not int
                or token < 0
                or token >= 128256
                for token in ids
            )
        ):

            raise ValueError(
                "Invalid generated token IDs"
            )

        require_equal(
            record["generated_tokens"],
            len(ids),
            "generated token count",
        )

        require_equal(
            record["generated_token_ids_sha256"],
            json_sha256(ids),
            "generated token checksum",
        )

        generation = self.experiment_signature[
            "generation_config"
        ]

        maximum = generation["max_new_tokens"]

        eos = self.experiment_signature[
            "eos_token_id"
        ]

        if len(ids) > maximum:

            raise ValueError(
                "Reference exceeds maximum output length"
            )

        if eos in ids[:-1]:

            raise ValueError(
                "Reference contains a nonterminal EOS token"
            )

        ended_with_eos = ids[-1] == eos

        reached_token_cap = (
            len(ids) == maximum
        )

        if not (
            ended_with_eos
            or reached_token_cap
        ):

            raise ValueError(
                "Reference ended before token cap without EOS"
            )

        require_equal(
            record["ended_with_eos"],
            ended_with_eos,
            "EOS status",
        )

        require_equal(
            record["reached_token_cap"],
            reached_token_cap,
            "token-cap status",
        )

        if not isinstance(
            record["generated_text"],
            str,
        ):

            raise ValueError(
                "Generated text must be a string"
            )

        if not isinstance(
            record["execution"],
            dict,
        ) or not record["execution"]:

            raise ValueError(
                "Missing execution provenance"
            )

        return record

    def load(
        self,
        expected_identity,
    ):

        path = self.checkpoint_path(
            expected_identity["dataset"],
            expected_identity["prompt_id"],
        )

        if not path.exists():

            return None

        record = json.loads(
            path.read_text()
        )

        return self.validate_record(
            record,
            expected_identity,
        )

    def save(
        self,
        record,
        expected_identity,
    ):

        self.validate_record(
            record,
            expected_identity,
        )

        path = self.checkpoint_path(
            expected_identity["dataset"],
            expected_identity["prompt_id"],
        )

        try:

            atomic_write_json(
                path,
                record,
            )

        except FileExistsError:

            existing = self.load(
                expected_identity
            )

            if existing != record:

                raise ValueError(
                    "Conflicting existing reference: "
                    f"{expected_identity['prompt_id']}"
                )

        return path

    def completed_records(
        self,
        expected_identities,
    ):

        records = []

        seen = set()

        expected_paths = set()

        for identity in expected_identities:

            key = (
                identity["dataset"],
                identity["prompt_id"],
            )

            if key in seen:

                raise ValueError(
                    f"Duplicate expected identity: {key}"
                )

            seen.add(key)

            expected_paths.add(
                self.checkpoint_path(*key)
            )

            record = self.load(identity)

            if record is not None:

                records.append(record)

        actual_paths = set(
            self.progress_root.glob("*/*.json")
        )

        unexpected = (
            actual_paths - expected_paths
        )

        if unexpected:

            raise ValueError(
                "Unexpected reference checkpoints: "
                f"{sorted(map(str, unexpected))}"
            )

        return records
