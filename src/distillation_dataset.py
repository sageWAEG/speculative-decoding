"""Response-only distillation dataset and dynamic padding."""

import json

from pathlib import Path

import torch

from torch.utils.data import Dataset

from src.config import PROJECT_ROOT

from src.reference_store import (
    file_sha256,
    json_sha256,
    verify_record_checksum,
)


DEFAULT_DATA_DIR = (
    PROJECT_ROOT
    / "data/train/teacher/reduced_5250"
)

IGNORE_INDEX = -100

MAX_INPUT_TOKENS = 512
MAX_RESPONSE_TOKENS = 128
MAX_SEQUENCE_LENGTH = 640

EXPECTED_COUNTS = {
    "train": 5000,
    "validation": 250,
}

EXPECTED_TEACHER_SIGNATURE = (
    "a105c4c485432e1beba5cc8f2e5a66c5e"
    "1fb1998088134fc53c2a583df0f8995"
)


class DistillationDataset(Dataset):

    """Load frozen teacher token sequences directly."""

    def __init__(
        self,
        subset,
        data_dir=DEFAULT_DATA_DIR,
    ):

        if subset not in EXPECTED_COUNTS:
            raise ValueError(
                f"Unsupported subset: {subset}"
            )

        self.subset = subset

        self.data_dir = Path(data_dir)

        self.response_path = (
            self.data_dir
            / f"{subset}_responses.jsonl"
        )

        self.metadata_path = (
            self.data_dir
            / f"{subset}_metadata.json"
        )

        self.metadata = json.loads(
            self.metadata_path.read_text()
        )

        assert self.metadata["status"] == "completed"

        assert (
            self.metadata["experiment_signature_sha256"]
            == EXPECTED_TEACHER_SIGNATURE
        )

        assert (
            file_sha256(self.response_path)
            == self.metadata["response_file"]["sha256"]
        )

        self.records = []

        with self.response_path.open(
            encoding="utf-8"
        ) as file:

            for line in file:

                row = json.loads(line)

                verify_record_checksum(row)

                assert (
                    row["experiment_signature_sha256"]
                    == EXPECTED_TEACHER_SIGNATURE
                )

                prompt_ids = row["input_token_ids"]

                response_ids = row["teacher_token_ids"]

                assert (
                    len(prompt_ids)
                    == row["input_tokens"]
                )

                assert (
                    len(response_ids)
                    == row["teacher_output_tokens"]
                )

                assert (
                    json_sha256(prompt_ids)
                    == row["input_token_ids_sha256"]
                )

                assert (
                    json_sha256(response_ids)
                    == row["teacher_token_ids_sha256"]
                )

                assert 1 <= len(prompt_ids) <= MAX_INPUT_TOKENS

                assert (
                    1 <= len(response_ids)
                    <= MAX_RESPONSE_TOKENS
                )

                input_ids = prompt_ids + response_ids

                labels = (
                    [IGNORE_INDEX] * len(prompt_ids)
                    + response_ids
                )

                assert len(input_ids) <= MAX_SEQUENCE_LENGTH

                self.records.append({
                    "prompt_id": row["prompt_id"],
                    "input_ids": input_ids,
                    "labels": labels,
                    "prompt_length": len(prompt_ids),
                    "response_length": len(response_ids),
                })

        assert (
            len(self.records)
            == EXPECTED_COUNTS[subset]
        )

        assert len({
            row["prompt_id"]
            for row in self.records
        }) == len(self.records)

    def __len__(self):

        return len(self.records)

    def __getitem__(self, index):

        row = self.records[index]

        return {
            "input_ids": row["input_ids"],
            "labels": row["labels"],
        }

    @property
    def lengths(self):

        return [
            len(row["input_ids"])
            for row in self.records
        ]

    @property
    def prompt_ids(self):

        return {
            row["prompt_id"]
            for row in self.records
        }

    def summary(self):

        prompt_tokens = sum(
            row["prompt_length"]
            for row in self.records
        )

        response_tokens = sum(
            row["response_length"]
            for row in self.records
        )

        return {
            "subset": self.subset,
            "examples": len(self),
            "prompt_tokens": prompt_tokens,
            "response_tokens": response_tokens,
            "sequence_tokens": (
                prompt_tokens + response_tokens
            ),
            "minimum_sequence_length": min(self.lengths),
            "maximum_sequence_length": max(self.lengths),
            "mean_sequence_length": (
                sum(self.lengths) / len(self)
            ),
        }


class DistillationCollator:

    """Right-pad sequences and mask all padding labels."""

    def __init__(
        self,
        pad_token_id,
        pad_to_multiple_of=8,
    ):

        self.pad_token_id = pad_token_id

        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):

        max_length = max(
            len(row["input_ids"])
            for row in features
        )

        if self.pad_to_multiple_of:

            multiple = self.pad_to_multiple_of

            max_length = (
                (max_length + multiple - 1)
                // multiple
            ) * multiple

        assert max_length <= MAX_SEQUENCE_LENGTH

        batch_input_ids = []

        batch_labels = []

        batch_attention_mask = []

        for row in features:

            input_ids = list(row["input_ids"])

            labels = list(row["labels"])

            assert len(input_ids) == len(labels)

            length = len(input_ids)

            padding = max_length - length

            batch_input_ids.append(
                input_ids
                + [self.pad_token_id] * padding
            )

            batch_labels.append(
                labels
                + [IGNORE_INDEX] * padding
            )

            batch_attention_mask.append(
                [1] * length
                + [0] * padding
            )

        return {
            "input_ids": torch.tensor(
                batch_input_ids,
                dtype=torch.long,
            ),

            "labels": torch.tensor(
                batch_labels,
                dtype=torch.long,
            ),

            "attention_mask": torch.tensor(
                batch_attention_mask,
                dtype=torch.long,
            ),
        }
