"""Reusable static-cache CUDA Graph draft decoder."""

import torch

from transformers.cache_utils import StaticCache

from experiments.optimization.cuda_graph_feasibility import (
    StaticGraphDecoder,
)


class ReusableStaticGraphDecoder:
    """
    Batch-size-one draft execution controller.

    The controller owns a persistent static KV cache
    and explicitly maintains its logical valid length.

    Graph outputs are borrowed buffers and must be
    consumed or cloned before another replay.
    """

    def __init__(self, model, capacity):

        self.model = model
        self.capacity = int(capacity)

        parameter = next(model.parameters())

        self.device = parameter.device
        self.dtype = parameter.dtype

        assert self.device == torch.device("cuda:0")
        assert self.dtype == torch.float16
        assert not model.training
        assert self.capacity > 0

        self.cache = StaticCache(
            config=model.config,
            max_batch_size=1,
            max_cache_len=self.capacity,
            device=self.device,
            dtype=self.dtype,
        )

        self.engine = StaticGraphDecoder(
            model=model,
            cache=self.cache,
            capacity=self.capacity,
            initial_position=0,
        )

        self.valid_length = 0

        self.captured = False
        self.capture_count = 0

        self.statistics = {
            "prefill_calls": 0,
            "graph_decode_calls": 0,
            "eager_append_calls": 0,
            "eager_append_tokens": 0,
            "rollback_calls": 0,
            "discarded_cache_positions": 0,
            "reset_calls": 0,
        }

    @torch.inference_mode()
    def capture(self):

        if self.captured:
            return

        assert self.valid_length == 0

        self.engine.capture()

        self.captured = True
        self.capture_count += 1

        # Remove entries written by graph warmup.
        # Reset preserves captured tensor addresses.

        self.cache.reset()

        self.valid_length = 0

        torch.cuda.synchronize()

    @torch.inference_mode()
    def reset(self):

        self.cache.reset()

        self.valid_length = 0

        self.statistics["reset_calls"] += 1

    def _check_input(self, input_ids):

        assert input_ids.ndim == 2
        assert input_ids.shape[0] == 1
        assert input_ids.shape[1] > 0

        assert input_ids.device == self.device
        assert input_ids.dtype == torch.long

        length = input_ids.shape[1]

        if self.valid_length + length > self.capacity:

            raise ValueError(
                "Static cache capacity exceeded: "
                f"{self.valid_length + length} "
                f"> {self.capacity}"
            )

        return length

    def _make_mask(self, valid_length):

        mask = torch.zeros(
            (1, self.capacity),
            device=self.device,
            dtype=torch.long,
        )

        mask[:, :valid_length] = 1

        return mask

    @torch.inference_mode()
    def append_eager(
        self,
        input_ids,
        logits_to_keep=1,
    ):

        length = self._check_input(input_ids)

        start = self.valid_length
        end = start + length

        positions = torch.arange(
            start,
            end,
            device=self.device,
            dtype=torch.long,
        )

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=self._make_mask(end),
            position_ids=positions.unsqueeze(0),
            cache_position=positions,
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=logits_to_keep,
            return_dict=True,
        )

        self.valid_length = end

        self.statistics["eager_append_calls"] += 1

        self.statistics["eager_append_tokens"] += length

        return outputs.logits

    @torch.inference_mode()
    def prefill(
        self,
        input_ids,
        logits_to_keep=1,
    ):

        assert self.valid_length == 0

        logits = self.append_eager(
            input_ids,
            logits_to_keep=logits_to_keep,
        )

        self.statistics["prefill_calls"] += 1

        return logits

    @torch.inference_mode()
    def decode(self, input_ids):

        assert self.captured

        length = self._check_input(input_ids)

        assert length == 1

        position = self.valid_length

        # Update persistent buffers directly.
        # No change to captured tensor addresses.

        self.engine.input_ids.copy_(input_ids)

        self.engine.cache_position.fill_(position)

        self.engine.attention_mask.zero_()

        self.engine.attention_mask[
            :, :position + 1
        ].fill_(1)

        self.engine.graph.replay()

        self.valid_length += 1

        self.statistics["graph_decode_calls"] += 1

        return self.engine.logits

    def rollback(self, new_length):

        new_length = int(new_length)

        if not 0 <= new_length <= self.valid_length:

            raise ValueError(
                "Invalid logical cache rollback: "
                f"{self.valid_length} -> {new_length}"
            )

        discarded = self.valid_length - new_length

        self.valid_length = new_length

        self.statistics["rollback_calls"] += 1

        self.statistics[
            "discarded_cache_positions"
        ] += discarded

        # Physical entries beyond new_length remain
        # allocated. Future forwards mask those entries
        # and overwrite positions before reusing them.

    def cache_addresses(self):

        return tuple(
            tensor.data_ptr()

            for tensor in (
                list(self.cache.key_cache)
                + list(self.cache.value_cache)
            )
        )

    def cache_memory_bytes(self):

        return sum(
            tensor.numel() * tensor.element_size()

            for tensor in (
                list(self.cache.key_cache)
                + list(self.cache.value_cache)
            )
        )
