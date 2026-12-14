"""Hugging Face speculative decoding baseline."""

import torch

from src.autoregressive import AutoregressiveGenerator
from src.generation import GenerationConfig
from src.model_loader import load_model_pair


class SpeculativeGenerator(AutoregressiveGenerator):
    """Speculative decoding with a fixed candidate-length limit."""

    def __init__(
        self,
        target_model,
        draft_model,
        tokenizer,
        device: str = "cuda:0",
        gamma: int = 4,
    ):

        super().__init__(
            model=target_model,
            tokenizer=tokenizer,
            device=device,
        )

        self.draft_model = draft_model

        draft_devices = {
            p.device
            for p in self.draft_model.parameters()
        }

        if draft_devices != {self.device}:
            raise ValueError(
                "Draft model parameters must reside on "
                f"{self.device}; found {draft_devices}"
            )

        self.draft_model.eval()

        target_vocab = self.model.config.vocab_size
        draft_vocab = self.draft_model.config.vocab_size

        if target_vocab != draft_vocab:
            raise ValueError(
                "Target and draft vocabularies must match"
            )

        if target_vocab != len(self.tokenizer):
            raise ValueError(
                "Model and tokenizer vocabularies must match"
            )

        self.set_gamma(gamma)

    @property
    def method(self) -> str:
        """Generation method identifier."""

        return "speculative"

    @property
    def gamma(self) -> int:
        """Maximum speculative candidate length."""

        return self._gamma

    def set_gamma(self, gamma: int) -> None:
        """Configure constant speculation length."""

        if (
            isinstance(gamma, bool)
            or not isinstance(gamma, int)
            or gamma < 1
        ):
            raise ValueError(
                "Gamma must be a positive integer"
            )

        self._gamma = gamma

        config = self.draft_model.generation_config

        config.num_assistant_tokens = gamma

        config.num_assistant_tokens_schedule = (
            "constant"
        )

        config.assistant_confidence_threshold = 0.0

    @classmethod
    def from_pretrained(
        cls,
        device: str = "cuda:0",
        attn_implementation: str = "sdpa",
        gamma: int = 4,
    ):
        """Load the pinned target and original draft."""

        target, draft, tokenizer = load_model_pair(
            device=device,
            attn_implementation=attn_implementation,
        )

        return cls(
            target_model=target,
            draft_model=draft,
            tokenizer=tokenizer,
            device=device,
            gamma=gamma,
        )

    def generation_kwargs(
        self,
        config: GenerationConfig,
    ) -> dict:
        """Configure assisted generation."""

        kwargs = super().generation_kwargs(config)

        # Reapply the selected speculation policy.
        self.set_gamma(self.gamma)

        # Keep draft generation settings consistent.
        draft_config = self.draft_model.generation_config

        draft_config.do_sample = config.do_sample
        draft_config.temperature = config.temperature
        draft_config.top_p = config.top_p

        draft_config.pad_token_id = (
            self.tokenizer.pad_token_id
        )

        draft_config.eos_token_id = (
            self.tokenizer.eos_token_id
        )

        kwargs["assistant_model"] = self.draft_model

        return kwargs

    def validate_context_length(
        self,
        input_tokens: int,
        max_new_tokens: int,
    ) -> None:
        """Validate both target and draft context limits."""

        super().validate_context_length(
            input_tokens,
            max_new_tokens,
        )

        draft_limit = getattr(
            self.draft_model.config,
            "max_position_embeddings",
            None,
        )

        if draft_limit is not None:

            if input_tokens + max_new_tokens > draft_limit:

                raise ValueError(
                    "Input and requested output exceed "
                    f"the draft context limit of {draft_limit}"
                )
