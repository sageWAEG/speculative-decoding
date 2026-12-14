"""Final CPU validation of the frozen E23 benchmark."""

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import transformers

from src.evaluation_data import sha256_file

from src.evaluation_loader import (
    MANIFEST_PATH,
    load_frozen_evaluation_manifest,
    load_frozen_evaluation_benchmark,
)

from src.model_loader import (
    load_model_config,
    load_tokenizer,
)


ROOT = Path(__file__).resolve().parents[1]

EXPECTED_MANIFEST_SHA256 = (
    "edbfbe53847840d672824fbea211c56c"
    "0881461a5a5dad505c516ed87cd5ce9d"
)


def main():

    assert sha256_file(MANIFEST_PATH) == (
        EXPECTED_MANIFEST_SHA256
    )

    manifest = load_frozen_evaluation_manifest()

    records = load_frozen_evaluation_benchmark()

    model_config = load_model_config()

    role = model_config["tokenizer"]["source"]

    entry = model_config[role]

    provenance = manifest["tokenizer"]

    assert entry["model_id"] == provenance["model_id"]

    assert entry["revision"] == provenance["revision"]

    tokenizer = load_tokenizer()

    assert len(tokenizer) == provenance["vocab_size"]

    assert tokenizer.bos_token_id == provenance["bos_token_id"]

    assert tokenizer.eos_token_id == provenance["eos_token_id"]

    assert tokenizer.pad_token_id == provenance["pad_token_id"]

    assert tokenizer.padding_side == provenance["padding_side"]

    assert tokenizer.is_fast == provenance["is_fast"]

    kwargs = {
        "return_tensors": "pt",
        "return_attention_mask": True,
    }

    assert kwargs == provenance["tokenization_kwargs"]

    context_limit = manifest[
        "input_policy"
    ]["shared_model_context_limit"]

    max_new_tokens = manifest[
        "generation_configuration"
    ]["max_new_tokens"]

    counts = Counter()
    tokens = Counter()

    results = []

    print("===== INDEPENDENT RETOKENIZATION =====")

    print("Manifest checksum: PASS")

    print("Tokenizer provenance: PASS")

    for record in records:

        inputs = tokenizer(
            record.prompt,
            **kwargs,
        )

        ids = inputs["input_ids"]

        mask = inputs["attention_mask"]

        assert ids.ndim == 2

        assert ids.shape[0] == 1

        assert ids.shape == mask.shape

        count = int(ids.shape[1])

        assert int(mask.sum().item()) == count

        assert count == record.input_tokens, (
            f"Token count mismatch: "
            f"{record.prompt_id}, "
            f"expected={record.input_tokens}, "
            f"actual={count}"
        )

        assert count + max_new_tokens <= context_limit

        token_ids = ids[0].tolist()

        token_hash = hashlib.sha256(
            json.dumps(
                token_ids,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

        results.append({
            "prompt_id": record.prompt_id,
            "dataset": record.dataset,
            "prompt_sha256": record.prompt_sha256,
            "historical_input_tokens": record.input_tokens,
            "verified_input_tokens": count,
            "input_token_ids_sha256": token_hash,
            "match": True,
        })

        counts[record.dataset] += 1

        tokens[record.dataset] += count

    assert len(results) == 300

    assert sum(tokens.values()) == 109456

    assert all(result["match"] for result in results)

    for name in manifest["datasets"]:

        assert counts[name] == 100

        assert tokens[name] == manifest["datasets"][name][
            "selected_statistics"
        ]["total_input_tokens"]

        print(f"\n===== {name.upper()} =====")

        print("Verified prompts:", counts[name])

        print("Verified input tokens:", tokens[name])

        print("Token-length mismatches: 0")

        print("Independent retokenization: PASS")

    artifact = {
        "validation_type":
            "frozen_evaluation_independent_retokenization",

        "timestamp_utc":
            datetime.now(timezone.utc).isoformat(),

        "benchmark_manifest_sha256":
            sha256_file(MANIFEST_PATH),

        "tokenizer": provenance,

        "software": {
            "transformers": transformers.__version__,
        },

        "source_sha256": {
            name: sha256_file(ROOT / name)
            for name in [
                "scripts/validate_frozen_evaluation.py",
                "src/evaluation_loader.py",
                "src/evaluation_data.py",
                "src/model_loader.py",
                "configs/models.yaml",
            ]
        },

        "dataset_counts": dict(counts),

        "dataset_input_tokens": dict(tokens),

        "verified_records": len(results),

        "verified_input_tokens": sum(tokens.values()),

        "token_length_mismatches": 0,

        "results": results,

        "model_weights_loaded": False,

        "gpu_execution": False,
    }

    output = ROOT / (
        "results/evaluation/"
        "frozen_benchmark_validation.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.open("x", encoding="utf-8") as file:

        json.dump(artifact, file, indent=2)

        file.write("\n")

    print("\n===== FINAL RESULT =====")

    print("Verified prompts:", len(results))

    print("Verified input tokens:", sum(tokens.values()))

    print("Token-length mismatches: 0")

    print("Independent benchmark retokenization: PASS")

    print("Validation artifact:", output.relative_to(ROOT))

    print("Artifact SHA256:", sha256_file(output))

    print("Model weights loaded: NO")

    print("GPU execution: NOT PERFORMED")


if __name__ == "__main__":
    main()
