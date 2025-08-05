# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.
from typing import Optional

import torch
from torch import Tensor


def gpt_model_forward(
        self,
        input_ids: Tensor,
        position_ids: Tensor,
        attention_mask: Tensor,
        decoder_input: Tensor = None,
        labels: Tensor = None,
        inference_params=None,
        packed_seq_params=None,
        extra_block_kwargs: dict = None,
        loss_mask: Optional[Tensor] = None,
) -> Tensor:
    # If decoder_input is provided (not None), then input_ids and position_ids are ignored.
    # Otherwise, apply embedding layer on input_ids and position_ids to get decoder_input.
    from megatron.training import get_args
    args = get_args()

    if not self.training and (hasattr(args, "rope_scaling_type") and args.rope_scaling_type == "longrope"):
        args.rope_scaling_original_max_position_embeddings = args.max_position_embeddings
    # Decoder embedding.
    if decoder_input is not None:
        pass
    elif self.pre_process:
        decoder_input = self.embedding(input_ids=input_ids, position_ids=position_ids)
        if args.scale_emb is not None:
            decoder_input = decoder_input * args.scale_emb
    else:
        # intermediate stage of pipeline
        # decoder will get hidden_states from encoder.input_tensor
        decoder_input = None

    # Rotary positional embeddings (embedding is None for PP intermediate devices)
    rotary_pos_emb = None
    if self.position_embedding_type == 'rope':
        rotary_seq_len = self.rotary_pos_emb.get_rotary_seq_len(
            inference_params, self.decoder, decoder_input, self.config
        )
        rotary_pos_emb = self.rotary_pos_emb(rotary_seq_len)

    # Run decoder.
    hidden_states = self.decoder(
        hidden_states=decoder_input,
        attention_mask=attention_mask,
        inference_params=inference_params,
        rotary_pos_emb=rotary_pos_emb,
        packed_seq_params=packed_seq_params,
        **(extra_block_kwargs or {}),
    )

    # logits and loss
    output_weight = None
    if self.share_embeddings_and_output_weights:
        output_weight = self.shared_embedding_or_output_weight()
    if self.mtp_process:
        hidden_states = self.mtp(
            input_ids=input_ids,
            position_ids=position_ids,
            labels=labels,
            loss_mask=loss_mask,
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            inference_params=inference_params,
            rotary_pos_emb=rotary_pos_emb,
            packed_seq_params=packed_seq_params,
            embedding=self.embedding,
            output_layer=self.output_layer,
            output_weight=output_weight,
            compute_language_model_loss=self.compute_language_model_loss,
            **(extra_block_kwargs or {}),
        )

    if self.final_layernorm is not None:
        hidden_states = self.final_layernorm(hidden_states)

    if not self.post_process:
        return hidden_states

    if args.dim_model_base is not None:
        hidden_states = hidden_states / (args.hidden_size / args.dim_model_base)
    if getattr(args, "task", False) and args.task[0] == 'needlebench':
        hidden_states = hidden_states[-100:]
    logits, _ = self.output_layer(hidden_states, weight=output_weight)

    # new add to scale logits
    if args.output_multiplier_scale:
        logits = logits * args.output_multiplier_scale

    if args.output_logit_softcapping:
        logits = logits / args.output_logit_softcapping
        logits = torch.tanh(logits)
        logits = logits * args.output_logit_softcapping

    if labels is None or args.mtp_num_layers >= 1:
        # [s b h] => [b s h]
        return logits.transpose(0, 1).contiguous()
    if args.is_instruction_dataset:
        labels = labels[:, 1:].contiguous()
        logits = logits[:-1, :, :].contiguous()
    loss = self.compute_language_model_loss(labels, logits)
    return loss
