"""Target-only autoregressive generation baseline."""

import torch

from src.generation import (
    GenerationConfig,
    GenerationResult,
)

from src.metrics import (
    measure_call,
    get_gpu_memory,
    reset_gpu_peak_memory,
)

from src.model_loader import (
    load_model,
    load_tokenizer,
)


class AutoregressiveGenerator:
    """Reusable target-only autoregressive generator."""

    def __init__(
        self,
        model,
        tokenizer,
        device: str = "cuda:0",
    ):

        self.device = torch.device(device)

        self.model = model
        self.tokenizer = tokenizer

        if self.device.type not in ("cpu", "cuda"):
            raise ValueError(
                f"Unsupported device: {self.device}"
            )

        if self.device.type == "cuda":

            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA is unavailable"
                )

            if self.device.index is None:
                self.device = torch.device(
                    "cuda",
                    torch.cuda.current_device(),
                )

        parameter_devices = {
            p.device for p in self.model.parameters()
        }

        if parameter_devices != {self.device}:
            raise ValueError(
                "Model parameters must reside on "
                f"{self.device}; found {parameter_devices}"
            )

        self.model.eval()

    @property
    def method(self) -> str:
        """Generation method identifier."""

        return "autoregressive"

    @property
    def gamma(self) -> int | None:
        """Speculation length, if applicable."""

        return None

    @classmethod
    def from_pretrained(
        cls,
        device: str = "cuda:0",
        attn_implementation: str = "sdpa",
    ):
        """Load only the pinned target model."""

        tokenizer = load_tokenizer()

        model = load_model(
            role="target",
            device=device,
            attn_implementation=attn_implementation,
        )

        return cls(
            model=model,
            tokenizer=tokenizer,
            device=device,
        )

    def prepare_inputs(self, prompt: str):
        """Tokenize one prompt and transfer it to the device."""

        if not isinstance(prompt, str):
            raise TypeError(
                "Prompt must be a string"
            )

        if not prompt.strip():
            raise ValueError(
                "Prompt cannot be empty"
            )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            return_attention_mask=True,
        )

        if inputs["input_ids"].shape[0] != 1:
            raise ValueError(
                "Baseline requires batch size 1"
            )

        if inputs["input_ids"].shape[1] < 1:
            raise ValueError(
                "Input must contain at least one token"
            )

        return inputs.to(self.device)

    def generation_kwargs(
        self,
        config: GenerationConfig,
    ) -> dict:
        """Build explicit generation arguments."""

        kwargs = config.to_generate_kwargs()

        kwargs.update({
            "pad_token_id": (
                self.tokenizer.pad_token_id
            ),

            "eos_token_id": (
                self.tokenizer.eos_token_id
            ),

            "num_beams": 1,
            "num_return_sequences": 1,
            "return_dict_in_generate": False,
            "output_scores": False,
        })

        return kwargs

    def validate_context_length(
        self,
        input_tokens: int,
        max_new_tokens: int,
    ) -> None:
        """Reject requests exceeding the model context limit."""

        context_limit = getattr(
            self.model.config,
            "max_position_embeddings",
            None,
        )

        if context_limit is not None:

            if input_tokens + max_new_tokens > context_limit:

                raise ValueError(
                    "Input and requested output exceed "
                    f"the context limit of {context_limit}"
                )

    def set_seed(self, seed: int) -> None:
        """Set the PyTorch random seed."""

        torch.manual_seed(seed)

        if self.device.type == "cuda":
            torch.cuda.manual_seed(seed)

    def warmup(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
        iterations: int = 1,
    ) -> None:
        """Execute untimed generation warm-up."""

        if iterations < 1:
            raise ValueError(
                "Warm-up iterations must be positive"
            )

        if config is None:
            config = GenerationConfig(
                max_new_tokens=8,
            )

        inputs = self.prepare_inputs(prompt)

        input_tokens = inputs["input_ids"].shape[1]

        self.validate_context_length(
            input_tokens,
            config.max_new_tokens,
        )

        kwargs = self.generation_kwargs(config)

        self.set_seed(config.seed)

        with torch.inference_mode():

            for _ in range(iterations):

                output = self.model.generate(
                    **inputs,
                    **kwargs,
                )

                del output

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def generate(
        self,
        prompt: str,
        prompt_id: str,
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        """Generate and measure one autoregressive response."""

        if config is None:
            config = GenerationConfig()

        if not isinstance(prompt_id, str):
            raise TypeError(
                "Prompt ID must be a string"
            )

        if not prompt_id.strip():
            raise ValueError(
                "Prompt ID cannot be empty"
            )

        inputs = self.prepare_inputs(prompt)

        input_tokens = (
            inputs["input_ids"].shape[1]
        )

        self.validate_context_length(
            input_tokens,
            config.max_new_tokens,
        )

        kwargs = self.generation_kwargs(config)

        self.set_seed(config.seed)

        if self.device.type == "cuda":
            reset_gpu_peak_memory(self.device)

        def execute_generation():

            return self.model.generate(
                **inputs,
                **kwargs,
            )

        with torch.inference_mode():

            output, timing = measure_call(
                execute_generation,
                device=self.device,
            )

        memory = None

        if self.device.type == "cuda":
            memory = get_gpu_memory(self.device)

        if output.ndim != 2:
            raise RuntimeError(
                "Unexpected generation output dimensions"
            )

        if output.shape[0] != 1:
            raise RuntimeError(
                "Expected exactly one generated sequence"
            )

        if not torch.equal(
            output[:, :input_tokens],
            inputs["input_ids"],
        ):
            raise RuntimeError(
                "Generated sequence does not preserve input"
            )

        generated_ids = (
            output[0, input_tokens:]
            .detach()
            .cpu()
            .tolist()
        )

        generated_tokens = len(generated_ids)

        if generated_tokens < 1:
            raise RuntimeError(
                "No new tokens were generated"
            )

        if generated_tokens > config.max_new_tokens:
            raise RuntimeError(
                "Generation exceeded the output token limit"
            )

        generated_text = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        )

        return GenerationResult(
            method=self.method,

            prompt_id=prompt_id,
            prompt=prompt,

            input_tokens=input_tokens,
            generated_tokens=generated_tokens,

            generated_token_ids=generated_ids,
            generated_text=generated_text,

            wall_time_seconds=(
                timing.wall_time_seconds
            ),

            cuda_event_seconds=(
                timing.cuda_event_seconds
            ),

            peak_allocated_gib=(
                memory.peak_allocated_gib
                if memory is not None
                else None
            ),

            peak_reserved_gib=(
                memory.peak_reserved_gib
                if memory is not None
                else None
            ),

            gamma=self.gamma,
        )
