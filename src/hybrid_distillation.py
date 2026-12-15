"""Full-vocabulary hybrid hard/soft distillation for LLaMA."""

import torch
import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint

from transformers import Trainer


class HybridDistillationTrainer(Trainer):

    def __init__(
        self,
        *args,
        teacher,
        hard_weight=0.5,
        temperature=1.0,
        token_chunk_size=32,
        **kwargs,
    ):

        super().__init__(
            *args,
            **kwargs,
        )

        self.teacher = teacher

        self.teacher.eval()

        self.teacher.requires_grad_(False)

        self.hard_weight = hard_weight

        self.temperature = temperature

        self.token_chunk_size = token_chunk_size

        self.model_accepts_loss_kwargs = True

        assert 0 <= hard_weight <= 1

        assert temperature > 0

        assert token_chunk_size > 0

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):

        input_ids = inputs["input_ids"]

        attention_mask = inputs["attention_mask"]

        labels = inputs["labels"]

        # Causal alignment:
        # hidden state at position t predicts token t+1.

        shifted_labels = labels[:, 1:]

        supervised_mask = shifted_labels.ne(-100)

        target_ids = shifted_labels[
            supervised_mask
        ]

        if target_ids.numel() == 0:

            raise RuntimeError(
                "No supervised response tokens"
            )

        # Run the frozen teacher backbone without
        # constructing full sequence vocabulary logits.

        with torch.no_grad():

            teacher_outputs = self.teacher.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )

            teacher_hidden = (
                teacher_outputs.last_hidden_state[
                    :, :-1, :
                ][supervised_mask]
            )

            del teacher_outputs

        # The PEFT model already has LoRA layers
        # injected into its original LLaMA backbone.

        student = model.get_base_model()

        student_outputs = student.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )

        student_hidden = (
            student_outputs.last_hidden_state[
                :, :-1, :
            ][supervised_mask]
        )

        del student_outputs

        assert (
            student_hidden.shape[0]
            == teacher_hidden.shape[0]
            == target_ids.numel()
        )

        hard_weight = self.hard_weight

        soft_weight = 1.0 - hard_weight

        temperature = self.temperature

        def chunk_loss(
            student_states,
            teacher_states,
            token_ids,
        ):

            # Compute full vocabulary teacher probabilities.
            # Teacher gradients are never constructed.

            with torch.no_grad():

                teacher_logits = (
                    self.teacher.lm_head(
                        teacher_states
                    ).float()
                )

                teacher_log_probs = F.log_softmax(
                    teacher_logits / temperature,
                    dim=-1,
                )

            student_logits = student.lm_head(
                student_states
            ).float()

            hard_loss = F.cross_entropy(
                student_logits,
                token_ids,
                reduction="sum",
            )

            student_log_probs = F.log_softmax(
                student_logits / temperature,
                dim=-1,
            )

            soft_loss = F.kl_div(
                student_log_probs,
                teacher_log_probs,
                reduction="sum",
                log_target=True,
            )

            soft_loss = (
                soft_loss * temperature**2
            )

            return (
                hard_weight * hard_loss
                + soft_weight * soft_loss
            )

        chunk_losses = []

        for start in range(
            0,
            target_ids.numel(),
            self.token_chunk_size,
        ):

            end = start + self.token_chunk_size

            chunk_inputs = (
                student_hidden[start:end],
                teacher_hidden[start:end],
                target_ids[start:end],
            )

            if torch.is_grad_enabled() and model.training:

                # Recompute vocabulary projections during
                # backward rather than retain every chunk's
                # full-vocabulary probability tensors.

                value = checkpoint(
                    chunk_loss,
                    *chunk_inputs,
                    use_reentrant=False,
                )

            else:

                value = chunk_loss(
                    *chunk_inputs
                )

            chunk_losses.append(value)

        total_loss = torch.stack(
            chunk_losses
        ).sum()

        if num_items_in_batch is None:

            denominator = target_ids.numel()

        else:

            denominator = num_items_in_batch

        if torch.is_tensor(denominator):

            denominator = denominator.to(
                total_loss.device
            )

        loss = total_loss / denominator

        if not torch.isfinite(loss):

            raise FloatingPointError(
                "Non-finite hybrid distillation loss"
            )

        if return_outputs:

            return loss, {"loss": loss}

        return loss
