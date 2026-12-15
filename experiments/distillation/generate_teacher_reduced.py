"""E13b: Reduced teacher dataset using existing response checkpoints."""

import fcntl
import json

from experiments.distillation import generate_teacher as base


TRAIN_COUNT = 5000
VALIDATION_COUNT = 250

EXPECTED_SIGNATURE = (
    "a105c4c485432e1beba5cc8f2e5a66c5e"
    "1fb1998088134fc53c2a583df0f8995"
)

ORIGINAL_OUTPUT = base.OUTPUT

REDUCED_OUTPUT = ORIGINAL_OUTPUT / "reduced_5250"

original_load_prompts = base.load_prompts


def load_reduced_prompts():

    subsets = original_load_prompts()

    subsets["train"] = subsets["train"][:TRAIN_COUNT]

    subsets["validation"] = subsets["validation"][
        :VALIDATION_COUNT
    ]

    assert len(subsets["train"]) == TRAIN_COUNT

    assert len(subsets["validation"]) == VALIDATION_COUNT

    assert subsets["pilot"] == subsets["train"][:100]

    return subsets


def main():

    # Preserve the original generation signature.
    signature = json.loads(
        (ORIGINAL_OUTPUT / "signature.json").read_text()
    )

    assert base.json_sha256(signature) == EXPECTED_SIGNATURE

    REDUCED_OUTPUT.mkdir(parents=True, exist_ok=True)

    # Acquire the original writer lock to prevent
    # concurrent generation against shared checkpoints.
    with (ORIGINAL_OUTPUT / ".writer.lock").open("a") as lock:

        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

        signature_path = REDUCED_OUTPUT / "signature.json"

        if not signature_path.exists():

            base.atomic_write_json(
                signature_path,
                signature,
            )

        else:

            assert json.loads(
                signature_path.read_text()
            ) == signature

        # Use reduced prompt subsets.
        base.load_prompts = load_reduced_prompts

        # Export final datasets separately.
        base.OUTPUT = REDUCED_OUTPUT

        # Continue using the ORIGINAL checkpoints.
        base.PROGRESS = ORIGINAL_OUTPUT / "progress"

        print("===== REDUCED DATASET =====")
        print("Training prompts:", TRAIN_COUNT)
        print("Validation prompts:", VALIDATION_COUNT)
        print("Shared checkpoints:", base.PROGRESS)
        print("Reduced output:", base.OUTPUT)

        # Reuse the original generation implementation.
        base.main()


if __name__ == "__main__":
    main()
