# Copyright 2025 Antgroup and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Configuration classes for BailingMoE V3.3 vision-language models."""

import os
from typing import Union

from transformers.configuration_utils import PretrainedConfig
from transformers.utils import logging

logger = logging.get_logger(__name__)


class BailingMoeV3Config(PretrainedConfig):
    """Configuration for the hybrid attention and mixture-of-experts text decoder."""

    model_type = "bailing_hybrid"

    def __init__(
        self,
        vocab_size=157184,
        hidden_size=2048,
        intermediate_size=5120,
        num_hidden_layers=20,
        num_attention_heads=16,
        num_key_value_heads=4,
        hidden_act="silu",
        use_qkv_bias=False,
        use_bias=False,
        rms_norm_eps=1e-06,
        tie_word_embeddings=False,
        embedding_dropout=0.0,
        attention_dropout=0.0,
        output_dropout=0.0,
        initializer_range=0.02,
        max_position_embeddings=32768,
        rope_theta=600000.0,
        use_cache=True,
        max_window_layers=20,
        rope_scaling=None,
        pad_token_id=156892,
        eos_token_id=156892,
        num_experts=256,
        num_shared_experts=1,
        num_experts_per_tok=8,
        n_group=8,
        topk_group=4,
        moe_intermediate_size=512,
        moe_shared_expert_intermediate_size=512,
        expert_swiglu_limit_list=None,
        share_expert_swiglu_limit_list=None,
        first_k_dense_replace=1,
        head_dim=128,
        output_router_logits=False,
        use_qk_norm=True,
        num_nextn_predict_layers=0,
        mtp_loss_scaling_factor=0,
        moe_router_enable_expert_bias=True,
        routed_scaling_factor=1.0,
        layer_group_size=5,
        kv_lora_rank=512,
        q_lora_rank=None,
        qk_rope_head_dim=64,
        v_head_dim=128,
        qk_nope_head_dim=128,
        rope_interleave=True,
        score_function="sigmoid",
        scoring_func="sigmoid",
        seq_aux=True,
        topk_method="noaux_tc",
        router_dtype="fp32",
        gated_attention_proj_granularity_type=None,
        no_kda_lora=False,
        kda_safe_gate=False,
        kda_lower_bound=None,
        short_conv_kernel_size=4,
        use_attention_residual=False,
        attention_residual_block_size=0,
        attn_res_split_attn_mlp=False,
        use_latent_moe=False,
        latent_moe_scale_factor=None,
        latent_moe_route_on_latent=False,
        use_power_adaptive_activation=False,
        power_adaptive_m=2.5,
        index_n_heads=None,
        index_head_dim=None,
        index_topk=None,
        index_compress_ratio=1,
        index_weighted_pooling=False,
        index_k_norm_type="LayerNorm",
        index_k_norm_eps=None,
        indexer_rope_interleave=True,
        **kwargs,
    ):
        self.num_hidden_layers = num_hidden_layers
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.use_qkv_bias = use_qkv_bias
        self.use_bias = use_bias
        self.rms_norm_eps = rms_norm_eps
        self.embedding_dropout = embedding_dropout
        self.attention_dropout = attention_dropout
        self.output_dropout = output_dropout
        self.num_nextn_predict_layers = num_nextn_predict_layers
        self.mtp_loss_scaling_factor = mtp_loss_scaling_factor
        self.initializer_range = initializer_range
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.use_cache = use_cache
        self.max_window_layers = max_window_layers
        self.head_dim = head_dim or self.hidden_size // self.num_attention_heads
        self.rope_scaling = rope_scaling
        self.use_qk_norm = use_qk_norm
        self.moe_router_enable_expert_bias = moe_router_enable_expert_bias
        self.routed_scaling_factor = routed_scaling_factor

        self.num_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.n_group = n_group
        self.topk_group = topk_group
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_shared_expert_intermediate_size = moe_shared_expert_intermediate_size
        self.expert_swiglu_limit_list = expert_swiglu_limit_list
        self.share_expert_swiglu_limit_list = share_expert_swiglu_limit_list
        self.first_k_dense_replace = first_k_dense_replace
        self.output_router_logits = output_router_logits

        self.layer_group_size = layer_group_size
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim

        self.score_function = score_function
        self.scoring_func = scoring_func
        self.seq_aux = seq_aux
        self.topk_method = topk_method
        self.v_head_dim = v_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.rope_interleave = rope_interleave
        self.router_dtype = router_dtype
        self.gated_attention_proj_granularity_type = gated_attention_proj_granularity_type
        self.no_kda_lora = no_kda_lora
        self.kda_safe_gate = kda_safe_gate
        self.kda_lower_bound = kda_lower_bound if kda_safe_gate else None
        self.short_conv_kernel_size = short_conv_kernel_size
        self.use_attention_residual = use_attention_residual
        self.attention_residual_block_size = attention_residual_block_size
        self.attn_res_split_attn_mlp = attn_res_split_attn_mlp
        self.use_latent_moe = use_latent_moe
        self.latent_moe_scale_factor = latent_moe_scale_factor
        self.latent_moe_route_on_latent = latent_moe_route_on_latent
        self.use_power_adaptive_activation = use_power_adaptive_activation
        self.power_adaptive_m = power_adaptive_m
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.index_topk = index_topk
        self.index_compress_ratio = index_compress_ratio
        self.index_weighted_pooling = index_weighted_pooling
        self.index_k_norm_type = index_k_norm_type
        self.index_k_norm_eps = index_k_norm_eps
        self.indexer_rope_interleave = indexer_rope_interleave

        if use_attention_residual and attention_residual_block_size < 2:
            raise ValueError("attention_residual_block_size must be at least 2")
        if use_latent_moe and not (latent_moe_scale_factor and 1 < latent_moe_scale_factor <= hidden_size):
            raise ValueError("latent_moe_scale_factor must be in (1, hidden_size]")
        if index_compress_ratio < 1:
            raise ValueError("index_compress_ratio must be positive")
        if index_compress_ratio > 1:
            if not index_topk or index_topk < 0 or index_topk % index_compress_ratio:
                raise ValueError("index_topk must be a positive multiple of index_compress_ratio")
            if not index_n_heads or index_n_heads < 1 or (index_head_dim or 0) < qk_rope_head_dim:
                raise ValueError("CSA requires index_n_heads > 0 and index_head_dim >= qk_rope_head_dim")
            if index_k_norm_type not in ("LayerNorm", "RMSNorm"):
                raise ValueError("Unsupported index_k_norm_type")

        if isinstance(layer_group_size, int):
            if layer_group_size <= 0:
                raise ValueError("layer_group_size must be positive")
        elif isinstance(layer_group_size, list):
            if any(kind not in (0, 1) for kind in layer_group_size):
                raise ValueError("layer_group_size entries must be 0 (MLA) or 1 (KDA)")
            if len(layer_group_size) != num_hidden_layers:
                raise ValueError(
                    "When layer_group_size is a list, its length must equal num_hidden_layers"
                )
        else:
            raise TypeError("layer_group_size must be an int or a list")

        super().__init__(
            pad_token_id=pad_token_id, eos_token_id=eos_token_id, tie_word_embeddings=tie_word_embeddings, **kwargs
        )

    @property
    def layers_block_type(self):
        """Return the attention type of each decoder layer."""
        if isinstance(self.layer_group_size, int):
            return [
                "attention"
                if (layer_idx + 1) % self.layer_group_size == 0 or layer_idx + 1 == self.num_hidden_layers
                else "linear_attention"
                for layer_idx in range(self.num_hidden_layers)
            ]
        return [
            "linear_attention" if layer_type == 1 else "attention"
            for layer_type in self.layer_group_size
        ]

    @property
    def linear_layer_ids(self):
        return [i for i, layer_type in enumerate(self.layers_block_type) if layer_type == "linear_attention"]

    @property
    def full_attention_layer_ids(self):
        return [i for i, layer_type in enumerate(self.layers_block_type) if layer_type == "attention"]


class Qwen3VLMoeVisionConfig(PretrainedConfig):
    """Configuration for the vision transformer and patch merger."""

    model_type = "qwen3_moe_vit"

    def __init__(
        self,
        depth=27,
        hidden_size=1152,
        hidden_act="gelu_pytorch_tanh",
        intermediate_size=4304,
        num_heads=16,
        in_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=3584,
        num_position_embeddings=2304,
        deepstack_visual_indexes=None,
        initializer_range=0.02,
        disable_merger_proj=False,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.depth = depth
        self.hidden_size = hidden_size
        self.hidden_act = hidden_act
        self.intermediate_size = intermediate_size
        self.num_heads = num_heads
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.temporal_patch_size = temporal_patch_size
        self.out_hidden_size = out_hidden_size
        self.num_position_embeddings = num_position_embeddings
        self.initializer_range = initializer_range
        self.deepstack_visual_indexes = (
            [8, 16, 24] if deepstack_visual_indexes is None else list(deepstack_visual_indexes)
        )
        self.disable_merger_proj = disable_merger_proj

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: Union[str, os.PathLike], **kwargs) -> "PretrainedConfig":
        cls._set_token_in_kwargs(kwargs)

        config_dict, kwargs = cls.get_config_dict(pretrained_model_name_or_path, **kwargs)

        if 'vision_config' in config_dict:
            config_dict = config_dict['vision_config']

        if "model_type" in config_dict and hasattr(cls, "model_type") and config_dict["model_type"] != cls.model_type:
            logger.warning(
                f"You are using a model of type {config_dict['model_type']} to instantiate a model of type "
                f"{cls.model_type}. This is not supported for all configurations of models and can yield errors."
            )

        return cls.from_dict(config_dict, **kwargs)


class BailingMoeV3VLConfig(PretrainedConfig):
    """Combined text and vision configuration for BailingMoE V3.3."""

    model_type = "bailing_moe_v3_vl"

    @property
    def llm_config(self):
        """Alias for text_config that avoids duplicating it during serialization."""
        return self.text_config

    def __init__(
        self,
        text_config=None,
        vision_config=None,
        image_token_id=151655,
        video_token_id=151656,
        vision_start_token_id=151652,
        video_start_token_id=157160,
        vision_end_token_id=151653,
        video_end_token_id=157161,
        tie_word_embeddings=False,
        mrope_section=None,
        **kwargs,
    ):
        legacy_text = kwargs.pop("llm_config", None)
        if text_config is None:
            text_config = legacy_text
        if isinstance(vision_config, dict):
            vision_config = Qwen3VLMoeVisionConfig(**vision_config)
        elif vision_config is None:
            vision_config = Qwen3VLMoeVisionConfig()

        if isinstance(text_config, dict):
            text_config = BailingMoeV3Config(**text_config)
        elif text_config is None:
            text_config = BailingMoeV3Config()

        self.vision_config = vision_config
        self.text_config = text_config
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.vision_start_token_id = vision_start_token_id
        self.video_start_token_id = video_start_token_id
        self.vision_end_token_id = vision_end_token_id
        self.video_end_token_id = video_end_token_id

        # Legacy configurations may specify the temporal and spatial RoPE sections at the top level.
        rope_parameters = getattr(text_config, "rope_parameters", None)
        if rope_parameters is None:
            rope_parameters = dict(getattr(text_config, "rope_scaling", None) or {})
        else:
            rope_parameters = dict(rope_parameters)

        if mrope_section is None:
            mrope_section = getattr(text_config, "mrope_section", rope_parameters.get("mrope_section", [12, 10, 10]))
        mrope_section = list(mrope_section)
        expected_mrope_dims = text_config.qk_rope_head_dim // 2
        if len(mrope_section) != 3 or sum(mrope_section) != expected_mrope_dims:
            raise ValueError(
                f"mrope_section must contain three entries summing to {expected_mrope_dims}, "
                f"got {mrope_section}"
            )
        self.mrope_section = mrope_section
        # Keep the text configuration and both RoPE parameter formats in sync.
        text_config.mrope_section = mrope_section

        rope_parameters.update(
            rope_type=rope_parameters.get("rope_type", rope_parameters.get("type", "default")),
            mrope_section=mrope_section,
            video_rope=rope_parameters.get("video_rope", True),
        )
        text_config.rope_parameters = dict(rope_parameters)
        text_config.rope_scaling = dict(rope_parameters)

        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
