#!/usr/bin/env python3
# coding=utf-8
#
# TransformerEngine-optimized ESM model.
# Adapted to use NVIDIA TransformerEngine for optimized attention and MLP layers.
#
# Notes:
# - Uses TransformerEngine for optimized transformer layers
# - Shapes follow the common [batch, seq_len, hidden_size] convention.
# - Attention masks expect 1 for tokens to keep and 0 for padding.
#
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Literal

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn import CrossEntropyLoss

try:
    import transformer_engine.pytorch as te
    from transformer_engine.pytorch.attention.rope import RotaryPositionEmbedding
except ImportError as e:
    raise ImportError(
        "TransformerEngine is required but not installed. "
        "Please install transformer-engine. "
        "For NVIDIA GPUs, use: pip install transformer-engine[pytorch]"
    ) from e


# ------------------------------
# Output containers
# ------------------------------

@dataclass
class BaseModelOutput:
	"""Container for encoder outputs without pooling."""
	last_hidden_state: torch.Tensor
	hidden_states: Optional[List[torch.Tensor]] = None


@dataclass
class MaskedLMOutput:
	loss: Optional[torch.Tensor]
	logits: torch.Tensor
	hidden_states: Optional[List[torch.Tensor]] = None


# ------------------------------
# Configuration
# ------------------------------

@dataclass
class EsmConfig:
	"""Minimal configuration for a simple ESM-like encoder model with TransformerEngine support."""
	# Vocab / embeddings
	vocab_size: int = 33
	hidden_size: int = 768
	max_position_embeddings: int = 1024
	pad_token_id: int = 1
	emb_layer_norm_before: bool = False
	position_embedding_type: str = "absolute"  # "absolute" or "rotary"
	token_dropout: bool = False
	mask_token_id: int = 32

	# Encoder
	num_hidden_layers: int = 12
	num_attention_heads: int = 12
	intermediate_size: int = 3072
	layer_norm_eps: float = 1e-5
	hidden_dropout_prob: float = 0.1
	attention_probs_dropout_prob: float = 0.1

	# Behavior
	output_hidden_states: bool = False
	initializer_range: float = 0.02

	# TransformerEngine-specific options
	qkv_weight_interleaved: bool = True
	encoder_activation: str = "gelu"
	attn_input_format: Literal["bshd", "thd"] = "bshd"
	fuse_qkv_params: bool = True
	micro_batch_size: Optional[int] = None
	max_seq_length: Optional[int] = None
	padded_vocab_size: Optional[int] = None
	attn_mask_type: str = "padding"
	dtype: Optional[torch.dtype] = None

	def __post_init__(self):
		"""Set padded_vocab_size with default fallback to vocab_size."""
		if self.padded_vocab_size is None:
			self.padded_vocab_size = self.vocab_size
		# Ensure padded_vocab_size is at least as large as vocab_size
		if self.padded_vocab_size < self.vocab_size:
			raise ValueError(
				f"padded_vocab_size ({self.padded_vocab_size}) must be greater than or equal to vocab_size ({self.vocab_size})"
			)


# ------------------------------
# Embeddings
# ------------------------------

def create_position_ids_from_input_ids(input_ids: torch.Tensor, padding_idx: int) -> torch.Tensor:
	"""
	Create position ids for input_ids. Padded tokens (== padding_idx) have position id == padding_idx.
	Non-pad tokens count up starting at padding_idx + 1.
	"""
	# mask: 1 for non-pad, 0 for pad
	mask = input_ids.ne(padding_idx).int()
	incremental_indices = (torch.cumsum(mask, dim=1) * mask) + padding_idx
	return incremental_indices.long()


class EsmEmbeddings(nn.Module):
	"""
	ESM-style embeddings:
	- word embeddings
	- optional pre-LN
	- absolute positional embeddings with padding-aware indexing
	- optional token dropout behavior for MLM
	"""

	def __init__(self, config: EsmConfig):
		super().__init__()
		self.config = config
		# Use padded_vocab_size for FP8 support
		self.word_embeddings = nn.Embedding(
			config.padded_vocab_size, config.hidden_size, padding_idx=config.pad_token_id
		)

		if config.emb_layer_norm_before:
			self.layer_norm = te.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
		else:
			self.layer_norm = None

		self.dropout = nn.Dropout(config.hidden_dropout_prob)

		# position_ids buffer (1, max_pos)
		self.position_embedding_type = getattr(config, "position_embedding_type", "absolute")
		self.register_buffer(
			"position_ids",
			torch.arange(config.max_position_embeddings).expand((1, -1)),
			persistent=False,
		)

		self.padding_idx = config.pad_token_id
		if self.position_embedding_type == "absolute":
			self.position_embeddings = nn.Embedding(
				config.max_position_embeddings,
				config.hidden_size,
				padding_idx=self.padding_idx,
			)

		self.token_dropout = config.token_dropout
		self.mask_token_id = config.mask_token_id

	def forward(
		self,
		input_ids: Optional[torch.Tensor] = None,
		position_ids: Optional[torch.Tensor] = None,
		inputs_embeds: Optional[torch.Tensor] = None,
		attention_mask: Optional[torch.Tensor] = None,
	) -> torch.Tensor:
		if input_ids is not None and inputs_embeds is not None:
			raise ValueError("Specify either input_ids or inputs_embeds, not both.")
		if input_ids is None and inputs_embeds is None:
			raise ValueError("One of input_ids or inputs_embeds must be provided.")

		if position_ids is None:
			if input_ids is not None:
				# padded tokens keep padding_idx; non-pad start at padding_idx + 1
				position_ids = create_position_ids_from_input_ids(input_ids, self.padding_idx)
			else:
				position_ids = self.create_position_ids_from_inputs_embeds(inputs_embeds)

		if inputs_embeds is None:
			embeddings = self.word_embeddings(input_ids)  # [B, S, H]
		else:
			embeddings = inputs_embeds

		# Token dropout behavior for MLM when using special mask token
		if self.token_dropout and input_ids is not None:
			embeddings = embeddings.masked_fill((input_ids == self.mask_token_id).unsqueeze(-1), 0.0)
			mask_ratio_train = 0.15 * 0.8  # consistent with ESM training
			src_lengths = attention_mask.sum(-1) if attention_mask is not None else torch.full(
				(input_ids.size(0),), fill_value=input_ids.size(1), dtype=torch.long, device=input_ids.device
			)
			mask_ratio_observed = (input_ids == self.mask_token_id).sum(-1).float() / src_lengths
			embeddings = (embeddings * (1 - mask_ratio_train) / (1 - mask_ratio_observed)[:, None, None]).to(embeddings.dtype)

		if self.position_embedding_type == "absolute":
			position_embeddings = self.position_embeddings(position_ids)
			embeddings = embeddings + position_embeddings

		if self.layer_norm is not None:
			embeddings = self.layer_norm(embeddings)

		if attention_mask is not None:
			embeddings = (embeddings * attention_mask.unsqueeze(-1)).to(embeddings.dtype)

		# ESM disables dropout here (line copied from BERT was disabled in reference)
		# embeddings = self.dropout(embeddings)
		return embeddings

	def create_position_ids_from_inputs_embeds(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
		"""
		Create position ids from the embeddings shape (no padding information).
		Positions start at padding_idx + 1.
		"""
		batch_size, seq_length = inputs_embeds.shape[:2]
		position_ids = torch.arange(
			self.padding_idx + 1,
			seq_length + self.padding_idx + 1,
			dtype=torch.long,
			device=inputs_embeds.device,
		)
		return position_ids.unsqueeze(0).expand(batch_size, -1)


# ------------------------------
# Encoder: TransformerEngine layers
# ------------------------------

class Encoder(nn.Module):
	"""Stack of TransformerEngine encoder layers with final LayerNorm."""

	def __init__(self, config: EsmConfig):
		super().__init__()
		self.config = config
		self.layers = nn.ModuleList(
			[
				te.TransformerLayer(
					hidden_size=config.hidden_size,
					ffn_hidden_size=config.intermediate_size,
					num_attention_heads=config.num_attention_heads,
					layernorm_epsilon=config.layer_norm_eps,
					hidden_dropout=config.hidden_dropout_prob,
					attention_dropout=config.attention_probs_dropout_prob,
					qkv_weight_interleaved=config.qkv_weight_interleaved,
					layer_number=i + 1,
					layer_type="encoder",
					self_attn_mask_type=config.attn_mask_type,
					activation=config.encoder_activation,
					attn_input_format=config.attn_input_format,
					seq_length=config.max_seq_length,
					micro_batch_size=config.micro_batch_size,
					num_gqa_groups=config.num_attention_heads,
					fuse_qkv_params=config.fuse_qkv_params,
					params_dtype=config.dtype,
					window_size=(-1, -1),
				)
				for i in range(config.num_hidden_layers)
			]
		)
		self.final_layer_norm = te.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

		# Rotary position embeddings support
		if config.position_embedding_type == "rotary":
			self.rotary_embeddings = RotaryPositionEmbedding(config.hidden_size // config.num_attention_heads)
			# Keep on CPU, pin for faster non_blocking H2D; don't persist in state_dict.
			if config.attn_input_format == "bshd":
				self.register_buffer(
					"te_rope_emb",
					self.rotary_embeddings(max_seq_len=config.max_position_embeddings).cpu().pin_memory(),
					persistent=False,
				)
			else:
				self.te_rope_emb = None
		else:
			self.rotary_embeddings = None
			self.te_rope_emb = None

	def forward(
		self,
		hidden_states: torch.Tensor,
		attention_mask: Optional[torch.Tensor] = None,
		output_hidden_states: bool = False,
		cu_seq_lens_q: Optional[torch.IntTensor] = None,
		cu_seq_lens_k: Optional[torch.IntTensor] = None,
		max_length_q: Optional[int] = None,
		max_length_k: Optional[int] = None,
	) -> BaseModelOutput:
		all_hidden_states: List[torch.Tensor] = []

		# Handle THD format
		if self.config.attn_input_format == "thd":
			if any(x is None for x in [cu_seq_lens_q, cu_seq_lens_k, max_length_q, max_length_k]):
				raise ValueError(
					"cu_seq_lens_q, cu_seq_lens_k, max_length_q, and max_length_k must be provided when using THD inputs."
				)
			assert hidden_states.dim() == 3 and hidden_states.size(0) == 1, (
				"THD expects embeddings shaped [1, total_tokens, hidden_size]."
			)
			hidden_states = hidden_states.squeeze(0)
		elif self.config.attn_input_format == "bshd":
			if any(x is not None for x in [cu_seq_lens_q, cu_seq_lens_k, max_length_q, max_length_k]):
				raise ValueError(
					"cu_seq_lens_q, cu_seq_lens_k, max_length_q, and max_length_k are not allowed when using BSHD inputs."
				)

		# Prepare rotary position embeddings if needed
		te_rope_emb = None
		if self.config.position_embedding_type == "rotary":
			if self.config.attn_input_format == "bshd":
				te_rope_emb = self.te_rope_emb.to(
					device=hidden_states.device, dtype=hidden_states.dtype, non_blocking=True
				)
				seq_len = hidden_states.shape[1]
				if te_rope_emb.size(0) < seq_len:
					raise RuntimeError(
						f"ROPE length {te_rope_emb.size(0)} < input seq length {seq_len}. "
						f"Increase max_position_embeddings."
					)
				te_rope_emb = te_rope_emb[:seq_len]
			elif self.config.attn_input_format == "thd":
				assert cu_seq_lens_q is not None
				te_rope_emb = self.rotary_embeddings(max_seq_len=cu_seq_lens_q[-1]).to(
					device=hidden_states.device, dtype=hidden_states.dtype, non_blocking=True
				)

		# TE expects boolean attention mask where True means masked (opposite of our convention)
		# Convert from [B, S] with 1=keep, 0=pad to boolean mask where True=masked
		# TransformerEngine expects [B, 1, 1, S] shape for padding masks
		te_attention_mask = None
		if attention_mask is not None:
			if attention_mask.dim() == 2:
				# [B, S] -> [B, 1, 1, S] for broadcasting (True = masked position)
				te_attention_mask = (attention_mask == 0).unsqueeze(1).unsqueeze(2).bool()
			elif attention_mask.dim() == 4:
				# Already in [B, 1, 1, S] or [B, 1, S, S] format
				te_attention_mask = (attention_mask < 0.5).bool()
			else:
				# Convert to boolean, True=masked
				te_attention_mask = (attention_mask == 0).bool()

		for layer in self.layers:
			if output_hidden_states:
				all_hidden_states.append(hidden_states)

			hidden_states = layer(
				hidden_states,
				attention_mask=te_attention_mask,
				rotary_pos_emb=te_rope_emb,
				cu_seqlens_q=cu_seq_lens_q,
				cu_seqlens_kv=cu_seq_lens_k,
				max_seqlen_q=max_length_q,
				max_seqlen_kv=max_length_k,
			)

		hidden_states = self.final_layer_norm(hidden_states)
		if output_hidden_states:
			all_hidden_states.append(hidden_states)

		return BaseModelOutput(
			last_hidden_state=hidden_states,
			hidden_states=all_hidden_states if output_hidden_states else None,
		)


# Keep EncoderLayer for backward compatibility (used in train_simple.py)
class EncoderLayer(nn.Module):
	"""Legacy EncoderLayer - kept for compatibility. Use Encoder with TransformerEngine instead."""
	def __init__(self, config: EsmConfig):
		super().__init__()
		raise RuntimeError(
			"EncoderLayer is deprecated. Use Encoder with TransformerEngine TransformerLayer instead."
		)


# ------------------------------
# Base model
# ------------------------------

class EsmPreTrainedModel(nn.Module):
	"""An abstract class to handle weights initialization."""

	def _init_weights(self, module: nn.Module):
		"""Initialize the weights.

		Args:
			module (nn.Module): The module to initialize the weights for.
		"""
		if isinstance(module, (nn.Linear, te.Linear, te.LayerNormLinear)):
			# Slightly different from the TF version which uses truncated_normal for initialization
			# cf https://github.com/pytorch/pytorch/pull/5617
			module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
			if module.bias is not None:
				module.bias.data.zero_()

		if isinstance(module, nn.Embedding):
			module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
			if module.padding_idx is not None:
				module.weight.data[module.padding_idx].zero_()

		if isinstance(module, (nn.LayerNorm, te.LayerNorm)):
			module.bias.data.zero_()
			module.weight.data.fill_(1.0)

		if isinstance(module, te.LayerNormLinear):
			module.layer_norm_weight.data.fill_(1.0)
			if module.layer_norm_bias is not None:
				module.layer_norm_bias.data.zero_()

	def init_weights(self):
		"""Initialize weights recursively."""
		self.apply(self._init_weights)

	def post_init(self):
		"""Post-initialization hook (can be overridden by subclasses)."""
		pass


class EsmModel(EsmPreTrainedModel):
	"""Encoder-only model providing sequence representations using TransformerEngine."""

	def __init__(self, config: EsmConfig):
		super().__init__()
		self.config = config
		# Create EsmEmbeddings with temporarily modified config to use padded vocab size
		# This ensures the word embeddings layer uses the padded vocabulary size for FP8 support
		original_vocab_size = config.vocab_size
		config.vocab_size = config.padded_vocab_size
		self.embeddings = EsmEmbeddings(config)
		config.vocab_size = original_vocab_size  # Restore original vocab_size
		self.encoder = Encoder(config)
		# Initialize weights and apply final processing
		self.init_weights()
		self.post_init()

	def get_input_embeddings(self) -> nn.Embedding:
		return self.embeddings.word_embeddings

	def set_input_embeddings(self, new_embeddings: nn.Embedding) -> None:
		self.embeddings.word_embeddings = new_embeddings

	def forward(
		self,
		input_ids: Optional[torch.Tensor] = None,          # [B, S]
		attention_mask: Optional[torch.Tensor] = None,     # [B, S] 1=keep, 0=pad
		position_ids: Optional[torch.Tensor] = None,       # [B, S]
		inputs_embeds: Optional[torch.Tensor] = None,      # [B, S, H]
		output_hidden_states: Optional[bool] = None,
		cu_seq_lens_q: Optional[torch.IntTensor] = None,
		cu_seq_lens_k: Optional[torch.IntTensor] = None,
		max_length_q: Optional[int] = None,
		max_length_k: Optional[int] = None,
	) -> BaseModelOutput:
		if output_hidden_states is None:
			output_hidden_states = self.config.output_hidden_states

		if input_ids is None and inputs_embeds is None:
			raise ValueError("One of input_ids or inputs_embeds must be provided.")

		if inputs_embeds is not None:
			batch_size, seq_length, _ = inputs_embeds.shape
			device = inputs_embeds.device
		else:
			batch_size, seq_length = input_ids.shape
			device = input_ids.device

		if attention_mask is None:
			attention_mask = torch.ones((batch_size, seq_length), device=device, dtype=torch.long)

		embedding_output = self.embeddings(
			input_ids=input_ids,
			position_ids=position_ids,
			inputs_embeds=inputs_embeds,
			attention_mask=attention_mask,
		)

		encoder_outputs = self.encoder(
			embedding_output,
			attention_mask=attention_mask,
			output_hidden_states=output_hidden_states,
			cu_seq_lens_q=cu_seq_lens_q,
			cu_seq_lens_k=cu_seq_lens_k,
			max_length_q=max_length_q,
			max_length_k=max_length_k,
		)

		return encoder_outputs


# ------------------------------
# Heads
# ------------------------------

class LMHead(nn.Module):
	"""Masked LM head: hidden -> vocab using TransformerEngine."""

	def __init__(self, config: EsmConfig):
		super().__init__()
		self.config = config
		self.dense = te.Linear(config.hidden_size, config.hidden_size)
		self.decoder = te.LayerNormLinear(
			config.hidden_size,
			config.padded_vocab_size,
			bias=True,
			eps=config.layer_norm_eps,
		)

	def forward(self, features: torch.Tensor) -> torch.Tensor:
		x = self.dense(features)
		x = F.gelu(x)
		x = self.decoder(x)
		# Truncate logits back to original vocab_size if padding was used
		if self.config.padded_vocab_size != self.config.vocab_size:
			x = x[..., : self.config.vocab_size]
		return x


# ------------------------------
# Task-specific models
# ------------------------------

class EsmForMaskedLM(EsmPreTrainedModel):
	"""Encoder + LM head for masked language modeling using TransformerEngine."""

	def __init__(self, config: EsmConfig):
		super().__init__()
		self.config = config
		self.esm = EsmModel(config)
		self.lm_head = LMHead(config)
		# Initialize weights and apply final processing
		self.init_weights()
		self.post_init()

	def get_output_embeddings(self) -> te.LayerNormLinear:
		return self.lm_head.decoder

	def set_output_embeddings(self, new_decoder: te.LayerNormLinear) -> None:
		self.lm_head.decoder = new_decoder

	def forward(
		self,
		input_ids: Optional[torch.Tensor] = None,
		attention_mask: Optional[torch.Tensor] = None,
		position_ids: Optional[torch.Tensor] = None,
		inputs_embeds: Optional[torch.Tensor] = None,
		labels: Optional[torch.Tensor] = None,  # [B, S] with -100 as ignore_index
		output_hidden_states: Optional[bool] = None,
		cu_seq_lens_q: Optional[torch.IntTensor] = None,
		cu_seq_lens_k: Optional[torch.IntTensor] = None,
		max_length_q: Optional[int] = None,
		max_length_k: Optional[int] = None,
	) -> MaskedLMOutput:
		outputs = self.esm(
			input_ids=input_ids,
			attention_mask=attention_mask,
			position_ids=position_ids,
			inputs_embeds=inputs_embeds,
			output_hidden_states=output_hidden_states,
			cu_seq_lens_q=cu_seq_lens_q,
			cu_seq_lens_k=cu_seq_lens_k,
			max_length_q=max_length_q,
			max_length_k=max_length_k,
		)
		sequence_output = outputs.last_hidden_state
		logits = self.lm_head(sequence_output)

		loss = None
		if labels is not None:
			loss_fct = CrossEntropyLoss(ignore_index=-100)
			loss = loss_fct(logits.view(-1, self.config.vocab_size), labels.view(-1))

		return MaskedLMOutput(loss=loss, logits=logits, hidden_states=outputs.hidden_states)
