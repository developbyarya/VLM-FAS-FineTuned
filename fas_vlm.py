"""
models/fas_vlm.py
=================
Core model: CLIP + CoOp Prompt Learning + Tip-Adapter

Architecture overview:
  ┌─────────────────────────────────────────────────────┐
  │  Input Image                                        │
  │      │                                              │
  │  CLIP Visual Encoder (frozen)                       │
  │      │                                              │
  │  Visual Features f_v ──────────────────────┐        │
  │      │                                     │        │
  │  MetaNet (optional) ──> ctx conditioning   │        │
  │      │                                     │        │
  │  Learnable Context Tokens [v1..vN] + class │        │
  │      │                                     │        │
  │  CLIP Text Encoder (frozen)                │        │
  │      │                                     │        │
  │  Text Features f_t ──> CLIP logits ◄───────┘        │
  │                              │                      │
  │  Tip-Adapter Cache           │                      │
  │  (few-shot cached features)  │                      │
  │      │                       │                      │
  │  Adapter logits              │                      │
  │      └──────── + ────────────┘                      │
  │            Final logits                             │
  └─────────────────────────────────────────────────────┘
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import clip


# ============================================================
#  PROMPT LEARNER (CoOp / CoCoOp style)
# ============================================================

class PromptLearner(nn.Module):
    """
    Learns soft context tokens prepended to class name tokens.
    Supports:
      - CSC (class-specific context): separate context per class
      - MetaNet (CoCoOp): conditions context on visual features
      - Flexible token position: front / middle / end
    """

    def __init__(
        self,
        class_names: List[str],
        clip_model: nn.Module,
        n_ctx: int = 16,
        ctx_init: str = "",
        class_token_position: str = "end",
        csc: bool = False,
        use_meta_net: bool = False,
        meta_net_hidden_dim: int = 128,
    ):
        super().__init__()
        self.n_cls = len(class_names)
        self.n_ctx = n_ctx
        self.class_token_position = class_token_position
        self.use_meta_net = use_meta_net

        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]  # text dim
        vis_dim = clip_model.visual.output_dim

        # ── Context vector initialization ──────────────────
        if ctx_init:
            # Use provided string as initialization
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
            self.n_ctx = n_ctx
        else:
            if csc:
                ctx_vectors = torch.empty(self.n_cls, n_ctx, ctx_dim, dtype=dtype)
            else:
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)

        self.ctx = nn.Parameter(ctx_vectors)  # learnable!

        # ── MetaNet: conditions ctx on image features ──────
        if use_meta_net:
            self.meta_net = nn.Sequential(
                nn.Linear(vis_dim, meta_net_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(meta_net_hidden_dim, ctx_dim),
            )
            self.meta_net = self.meta_net.half() if dtype == torch.float16 else self.meta_net

        # ── Tokenize class names ───────────────────────────
        classnames_tokens = [f"a photo of a {c.replace('_', ' ')}" for c in class_names]
        tokenized = clip.tokenize(classnames_tokens)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized).type(dtype)

        # Save fixed parts (SOS, class token, EOS)
        self.register_buffer("token_prefix", embedding[:, :1, :])   # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])  # class + EOS

        self.ctx_dim = ctx_dim
        self.csc = csc

        # Compute token lengths for proper truncation
        self.tokenized_prompts = tokenized  # needed for text encoder

    def forward(self, im_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Returns constructed prompt embeddings [n_cls, seq_len, ctx_dim].
        If use_meta_net, im_features [B, vis_dim] should be provided.
        """
        if self.csc:
            ctx = self.ctx  # [n_cls, n_ctx, ctx_dim]
        else:
            ctx = self.ctx.unsqueeze(0).expand(self.n_cls, -1, -1)  # [n_cls, n_ctx, ctx_dim]

        # Condition on image features (CoCoOp)
        if self.use_meta_net and im_features is not None:
            bias = self.meta_net(im_features)  # [B, ctx_dim]
            bias = bias.unsqueeze(1)           # [B, 1, ctx_dim]
            ctx = ctx.unsqueeze(0)             # [1, n_cls, n_ctx, ctx_dim]
            ctx = ctx + bias.unsqueeze(2)      # [B, n_cls, n_ctx, ctx_dim]

            prefix = self.token_prefix.unsqueeze(0).expand(im_features.size(0), -1, -1, -1)
            suffix = self.token_suffix.unsqueeze(0).expand(im_features.size(0), -1, -1, -1)
        else:
            prefix = self.token_prefix  # [n_cls, 1, ctx_dim]
            suffix = self.token_suffix  # [n_cls, *, ctx_dim]

        if self.class_token_position == "end":
            prompts = torch.cat([prefix, ctx, suffix], dim=-2)
        elif self.class_token_position == "front":
            prompts = torch.cat([prefix, suffix[:, :1, :], ctx, suffix[:, 1:, :]], dim=-2)
        elif self.class_token_position == "middle":
            half = self.n_ctx // 2
            prompts = torch.cat(
                [prefix, ctx[:, :half, :], suffix[:, :1, :], ctx[:, half:, :], suffix[:, 1:, :]],
                dim=-2,
            )
        else:
            raise ValueError(f"Unknown class_token_position: {self.class_token_position}")

        return prompts


# ============================================================
#  TIP-ADAPTER
# ============================================================

class TipAdapter(nn.Module):
    """
    Tip-Adapter: training-free or fine-tunable adapter on top of CLIP.

    In training-free mode: F = softmax(-beta * (1 - cache_keys @ query^T))
    In finetune mode: cache_keys are updated via backprop.

    Reference: "Tip-Adapter: Training-free CLIP-Adapter for Few-shot Classification"
    """

    def __init__(
        self,
        visual_dim: int,
        n_classes: int,
        alpha: float = 1.0,
        beta: float = 5.5,
        use_mlp: bool = False,
        adapter_hidden_dim: int = 256,
    ):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha))
        self.beta = nn.Parameter(torch.tensor(beta))
        self.use_mlp = use_mlp

        # Cache will be set after feature extraction
        self.cache_keys: Optional[nn.Parameter] = None    # [n_cached, visual_dim]
        self.cache_values: Optional[nn.Parameter] = None  # [n_cached, n_classes]

        # Optional MLP adapter (replaces simple cache matching)
        if use_mlp:
            self.adapter = nn.Sequential(
                nn.Linear(visual_dim, adapter_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(adapter_hidden_dim, n_classes),
            )
        
        self.visual_dim = visual_dim
        self.n_classes = n_classes

    def set_cache(self, cache_keys: torch.Tensor, cache_values: torch.Tensor, trainable: bool = True):
        """
        Set the few-shot cache.
        cache_keys   [N, visual_dim]   - normalized CLIP image features
        cache_values [N, n_classes]    - one-hot or soft labels
        """
        if trainable:
            self.cache_keys = nn.Parameter(cache_keys)
            self.cache_values = nn.Parameter(cache_values)
        else:
            self.register_buffer("cache_keys", cache_keys)
            self.register_buffer("cache_values", cache_values)

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        """
        image_features: [B, visual_dim] (L2-normalized)
        Returns adapter logits: [B, n_classes]
        """
        if self.use_mlp:
            return self.adapter(image_features)

        if self.cache_keys is None:
            raise RuntimeError("TipAdapter cache is not set. Call set_cache() first.")

        # Cosine similarity: [B, N_cached]
        affinity = image_features @ self.cache_keys.T

        # Exponential kernel
        cache_logits = ((-1) * (self.beta - self.beta * affinity)).exp()  # [B, N_cached]

        # Aggregate with cache values: [B, n_classes]
        adapter_logits = cache_logits @ self.cache_values

        return self.alpha * adapter_logits


# ============================================================
#  TEXT ENCODER WRAPPER
# ============================================================

class TextEncoder(nn.Module):
    """Wraps CLIP transformer text encoder for use with learned prompts."""

    def __init__(self, clip_model: nn.Module):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts: torch.Tensor, tokenized_prompts: torch.Tensor) -> torch.Tensor:
        """
        prompts          [n_cls, seq_len, ctx_dim]
        tokenized_prompts [n_cls, seq_len]
        Returns text features [n_cls, embed_dim]
        """
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # [seq, batch, dim]
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # [batch, seq, dim]
        x = self.ln_final(x).type(self.dtype)
        # Take features at EOS token position
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)]
        x = x @ self.text_projection
        return x


# ============================================================
#  MAIN FAS-VLM MODEL
# ============================================================

class FASVLMModel(nn.Module):
    """
    Full FAS model: CLIP + Prompt Learner + Tip-Adapter.

    Only prompt_learner.ctx (and optionally meta_net) + tip_adapter
    parameters are updated during training. CLIP backbone stays frozen.
    """

    def __init__(
        self,
        class_names: List[str],
        clip_model_name: str = "ViT-B/16",
        # Prompt learning args
        n_ctx: int = 16,
        ctx_init: str = "",
        class_token_position: str = "end",
        csc: bool = False,
        use_meta_net: bool = True,
        meta_net_hidden_dim: int = 128,
        # Tip-Adapter args
        tip_alpha: float = 1.0,
        tip_beta: float = 5.5,
        tip_use_mlp: bool = False,
        adapter_hidden_dim: int = 256,
        # General
        device: str = "cuda",
        logit_scale_init: float = 4.6052,  # CLIP default = log(1/0.01)
    ):
        super().__init__()
        self.class_names = class_names
        self.n_cls = len(class_names)

        # ── Load CLIP ──────────────────────────────────────
        clip_model, _ = clip.load(clip_model_name, device=device, jit=False)
        clip_model.float()  # convert to FP32 for stable training

        visual_dim = clip_model.visual.output_dim
        self.visual_dim = visual_dim

        # ── Sub-modules ────────────────────────────────────
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.prompt_learner = PromptLearner(
            class_names=class_names,
            clip_model=clip_model,
            n_ctx=n_ctx,
            ctx_init=ctx_init,
            class_token_position=class_token_position,
            csc=csc,
            use_meta_net=use_meta_net,
            meta_net_hidden_dim=meta_net_hidden_dim,
        )
        self.tip_adapter = TipAdapter(
            visual_dim=visual_dim,
            n_classes=self.n_cls,
            alpha=tip_alpha,
            beta=tip_beta,
            use_mlp=tip_use_mlp,
            adapter_hidden_dim=adapter_hidden_dim,
        )

        self.logit_scale = nn.Parameter(torch.ones([]) * logit_scale_init)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts

        # ── Freeze backbone ────────────────────────────────
        self._freeze_backbone()

    def _freeze_backbone(self):
        """Freeze CLIP visual and text encoders."""
        for param in self.image_encoder.parameters():
            param.requires_grad_(False)
        for param in self.text_encoder.parameters():
            param.requires_grad_(False)

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """Returns L2-normalized image features."""
        features = self.image_encoder(images)
        return F.normalize(features, dim=-1)

    def encode_text(self, im_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Returns L2-normalized text features using learned prompts."""
        prompts = self.prompt_learner(im_features)  # [n_cls, seq, dim] or [B, n_cls, seq, dim]
        tokenized = self.tokenized_prompts

        if prompts.dim() == 4:
            # CoCoOp: batch-level context
            B = prompts.shape[0]
            text_features = []
            for i in range(B):
                tf = self.text_encoder(prompts[i], tokenized)
                text_features.append(tf)
            text_features = torch.stack(text_features)  # [B, n_cls, dim]
        else:
            text_features = self.text_encoder(prompts, tokenized)  # [n_cls, dim]

        return F.normalize(text_features, dim=-1)

    def forward(
        self, images: torch.Tensor, use_adapter: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        Returns:
          logits       [B, n_cls] - final logits (CLIP + adapter)
          clip_logits  [B, n_cls] - CLIP-only logits (for monitoring)
        """
        # Image features
        im_features = self.encode_image(images)  # [B, visual_dim]

        # Text features (with meta-net conditioning if enabled)
        text_features = self.encode_text(im_features)  # [n_cls, dim] or [B, n_cls, dim]

        # CLIP logits
        logit_scale = self.logit_scale.exp().clamp(max=100.0)
        if text_features.dim() == 3:
            # CoCoOp: [B, n_cls, dim] x [B, dim, 1] -> [B, n_cls]
            clip_logits = logit_scale * (text_features * im_features.unsqueeze(1)).sum(-1)
        else:
            clip_logits = logit_scale * im_features @ text_features.T  # [B, n_cls]

        # Tip-Adapter logits
        if use_adapter and self.tip_adapter.cache_keys is not None:
            adapter_logits = self.tip_adapter(im_features)  # [B, n_cls]
            logits = clip_logits + adapter_logits
        else:
            logits = clip_logits

        return logits, clip_logits

    def get_trainable_params(self) -> Dict[str, List[nn.Parameter]]:
        """Returns grouped trainable parameters for optimizer."""
        prompt_params = list(self.prompt_learner.parameters())
        adapter_params = list(self.tip_adapter.parameters())
        logit_scale_param = [self.logit_scale]

        return {
            "prompt_learner": prompt_params,
            "tip_adapter": adapter_params,
            "logit_scale": logit_scale_param,
        }

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def total_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
