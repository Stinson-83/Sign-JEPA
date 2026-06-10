import torch
import torch.nn as nn
from transformers import Blip2QFormerConfig, Blip2QFormerModel
from transformers.models.blip_2.modeling_blip_2 import Blip2QFormerIntermediate, Blip2QFormerOutput


class SpatialAttentionPooler(nn.Module):
    """Learnable single-query attention pooling over V-JEPA patch tokens.

    Replaces spatial mean-pooling so the model can focus on sign-relevant
    regions (hands, face) rather than averaging all patches uniformly.

    Input:  [..., N_patches, D]
    Output: [..., D]  (same trailing dim, patch dim collapsed)
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.query = nn.Parameter(torch.empty(embed_dim))
        nn.init.normal_(self.query, std=0.02)
        self.scale = embed_dim ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # scores: [..., P] via dot-product with learned query
        scores = torch.einsum("...pd,d->...p", x, self.query) * self.scale
        weights = scores.softmax(dim=-1)          # [..., P]
        return torch.einsum("...p,...pd->...d", weights, x)  # [..., D]

class QueryMoEIntermediate(nn.Module):
    """
    Replaces the standard FFN intermediate layer with 2 parallel Video Experts.
    The routing operates across Temporal and Summary queries.
    """
    def __init__(self, config, num_t, num_sm):
        super().__init__()
        self.num_t = num_t
        self.num_sm = num_sm
        
        self.t_interm = Blip2QFormerIntermediate(config)
        self.sm_interm = Blip2QFormerIntermediate(config)
        
    def forward(self, hidden_states):
        n1 = self.num_t
        
        # Route the temporal queries to the temporal expert
        t_h = self.t_interm(hidden_states[:, :n1])
        # Route the summary queries to the summary expert
        sm_h = self.sm_interm(hidden_states[:, n1:])
        
        return torch.cat([t_h, sm_h], dim=1)


class QueryMoEOutput(nn.Module):
    """
    Replaces the standard FFN output layer with 2 parallel Video Experts.
    The routing operates across Temporal and Summary queries.
    """
    def __init__(self, config, num_t, num_sm):
        super().__init__()
        self.num_t = num_t
        self.num_sm = num_sm
        
        self.t_out = Blip2QFormerOutput(config)
        self.sm_out = Blip2QFormerOutput(config)
        
    def forward(self, hidden_states, input_tensor):
        n1 = self.num_t
        
        # Route the temporal queries to the temporal expert
        t_out = self.t_out(hidden_states[:, :n1], input_tensor[:, :n1])
        # Route the summary queries to the summary expert
        sm_out = self.sm_out(hidden_states[:, n1:], input_tensor[:, n1:])
        
        return torch.cat([t_out, sm_out], dim=1)


class SignLanguageVideoQFormer(nn.Module):
    """
    Spatio-Temporal Q-Former for Indian Sign Language translation.
    
    Redesigned to operate on semantic temporal clip embeddings (e.g., from V-JEPA2.1).
    Since inputs are already spatially aggregated, temporally aware, and semantically rich,
    all spatial query logic has been removed. This model focuses strictly on temporal 
    reasoning and temporal-language alignment acting as a bottleneck.
    """
    def __init__(self, cfg):
        super().__init__()
        
        self.qformer_name = getattr(cfg.model, "qformer_name", "Salesforce/blip2-opt-2.7b")
        self.query_dim = getattr(cfg.model, "query_dim", 768)
        self.vjepa_dim = getattr(cfg.model, "vjepa_dim", 1408)
        
        # Query Design: Only Temporal and Summary queries are used
        self.num_t = getattr(cfg.model, "num_t_queries", 28)
        self.num_sm = getattr(cfg.model, "num_sm_queries", 4)
        self.total_queries = self.num_t + self.num_sm
        
        # Max video length for temporal positional embeddings
        self.max_video_len = getattr(cfg.data, "max_seq_len", 80) if hasattr(cfg, "data") else 80
        
        # Build QFormer config entirely from our YAML — no HuggingFace download needed.
        qformer_config = Blip2QFormerConfig(
            hidden_size=self.query_dim,
            num_hidden_layers=getattr(cfg.model, "qformer_num_layers", 12),
            num_attention_heads=getattr(cfg.model, "qformer_num_heads", 12),
            intermediate_size=getattr(cfg.model, "qformer_intermediate_size", 3072),
            encoder_hidden_size=getattr(cfg.model, "qformer_encoder_hidden_size", 1408),
            cross_attention_frequency=getattr(cfg.model, "qformer_cross_attn_freq", 2),
        )
        self.encoder_hidden_size = qformer_config.encoder_hidden_size

        # If the visual embedding dim differs from what the QFormer cross-attention
        # expects, add a trainable projection.  This lets you use e.g. 1024-dim
        # V-JEPA embeddings without touching the pretrained cross-attention weights.
        if self.vjepa_dim != self.encoder_hidden_size:
            self.vis_proj = nn.Linear(self.vjepa_dim, self.encoder_hidden_size, bias=False)
        else:
            self.vis_proj = nn.Identity()

        # Spatial pooling: "mean" (done at data load time) or "attention" (learnable, applied here)
        self.spatial_pool_type = getattr(cfg.model, "spatial_pool_type", "mean")
        if self.spatial_pool_type == "attention":
            self.spatial_pooler = SpatialAttentionPooler(self.vjepa_dim)

        # Temporal positional embeddings live in vjepa_dim space (added before vis_proj)
        self.temporal_pos_embed = nn.Parameter(torch.zeros(1, self.max_video_len, self.vjepa_dim))
        self.temporal_pos_embed.data.normal_(mean=0.0, std=0.02)
        
        # BLIP-2 Q-Former Backbone
        self.qformer = Blip2QFormerModel(qformer_config)

        self.use_moe = getattr(cfg.model, "qformer_use_moe", True)
        if self.use_moe:
            for layer in self.qformer.encoder.layer:
                layer.intermediate_query = QueryMoEIntermediate(qformer_config, self.num_t, self.num_sm)
                layer.output_query = QueryMoEOutput(qformer_config, self.num_t, self.num_sm)
        # when use_moe=False, the standard single-FFN Blip2QFormerIntermediate/Output layers
        # already installed by Blip2QFormerModel are left in place
        
        # Combined learnable query tokens (Temporal + Summary)
        self.query_tokens = nn.Parameter(torch.zeros(1, self.total_queries, self.query_dim))
        self.query_tokens.data.normal_(mean=0.0, std=qformer_config.initializer_range)

    def forward(
        self,
        s_v: torch.Tensor,
        mask: torch.Tensor,
        return_dict: bool = True
    ) -> dict:
        """
        Args:
            s_v:  [B, N, D] or [B, N, P, D] — clip embeddings from V-JEPA.
                  4D form is used when spatial_pool_type == "attention"; the
                  patch dim P is collapsed here by the learnable SpatialAttentionPooler.
            mask: [B, N] bool — True = real clip, False = padding
        Returns:
            {"query_output": [B, Q, 768]}
        """
        assert s_v.dim() in (3, 4), f"Expected s_v 3D [B,N,D] or 4D [B,N,P,D], got {s_v.dim()}D"
        assert mask.dim() == 2, f"Expected mask 2D [B, N], got {mask.dim()}D"

        # 0. Spatial pooling (attention mode): [B, N, P, D] → [B, N, D]
        if s_v.dim() == 4:
            s_v = self.spatial_pooler(s_v)

        assert not torch.isnan(s_v).any(), "NaN values detected in visual embeddings"

        B, N, _ = s_v.shape

        # 1. Add Temporal Positional Embeddings
        # Ensure we don't exceed max_video_len defined during initialization
        seq_len = min(N, self.max_video_len)
        
        # Truncate inputs if they exceed max_seq_len (should be handled by collate, but defensive here)
        s_v = s_v[:, :seq_len, :]
        mask = mask[:, :seq_len]
        
        # Apply temporal positional embeddings (in vjepa_dim space)
        s_v = s_v + self.temporal_pos_embed[:, :seq_len, :]

        # 2. Project to encoder_hidden_size if dims differ (e.g. 1024 → 1408)
        encoder_hidden_states = self.vis_proj(s_v)  # [B, N, encoder_hidden_size]
        
        # 3. Standard HF-compatible Cross-Attention Masking
        # Removed custom 3D routing mask. Now all queries attend to all valid temporal clip embeddings.
        # Expects: [B, N] where True (or 1) = valid clip, False (or 0) = padding
        encoder_attention_mask = mask.long()
        
        query_embeds = self.query_tokens.expand(B, -1, -1)

        # 4. Forward through the HF BLIP-2 QFormer (visual-only in newer API).
        outputs = self.qformer(
            query_embeds=query_embeds,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            return_dict=True,
        )
        
        query_output = outputs.last_hidden_state[:, :self.total_queries, :]  # [B, Q, 768]
        return {"query_output": query_output}

    @classmethod
    def from_pretrained_weights(cls, cfg):
        """Loads HuggingFace weights and carefully copies them into the simplified MoE experts."""
        model = cls(cfg)
        model_name = getattr(cfg.model, "qformer_name", "Salesforce/blip2-opt-2.7b")
        
        print(f"Loading pretrained Q-Former weights from '{model_name}'...")
        from transformers import Blip2Model
        pretrained_blip2 = Blip2Model.from_pretrained(model_name)
        pretrained_qformer = pretrained_blip2.qformer
        
        # Load core self-attention and text-branch weights (ignoring new MoE layers)
        model.qformer.load_state_dict(pretrained_qformer.state_dict(), strict=False)
        
        # Distribute the generic BLIP-2 pretrained FFN weights to initialize both experts equally
        for i, pt_layer in enumerate(pretrained_qformer.encoder.layer):
            moe_interm = model.qformer.encoder.layer[i].intermediate_query
            moe_out = model.qformer.encoder.layer[i].output_query
            
            moe_interm.t_interm.load_state_dict(pt_layer.intermediate_query.state_dict())
            moe_interm.sm_interm.load_state_dict(pt_layer.intermediate_query.state_dict())
            
            moe_out.t_out.load_state_dict(pt_layer.output_query.state_dict())
            moe_out.sm_out.load_state_dict(pt_layer.output_query.state_dict())
            
        # Distribute original 32 BLIP-2 queries across the Temporal and Summary query pools
        pt_queries = pretrained_blip2.query_tokens.data
        pt_num_queries = pt_queries.shape[1]
        
        # Cycle through pretrained queries to fill temporal queries
        for i in range(model.num_t):
            model.query_tokens.data[:, i] = pt_queries[:, i % pt_num_queries]
            
        # Cycle through pretrained queries to fill summary queries
        for i in range(model.num_sm):
            model.query_tokens.data[:, model.num_t + i] = pt_queries[:, i % pt_num_queries]
        
        del pretrained_blip2
        return model

    @classmethod
    def from_bert_weights(cls, cfg):
        """
        Initialise from bert-base-uncased (~440 MB) instead of full BLIP-2 (~5 GB).

        BERT provides self-attention + FFN weights for the QFormer's text-side
        layers.  Cross-attention layers (unique to BLIP-2, attend to visual
        features) have no BERT equivalent and are left randomly initialised.

        Good middle ground: much better initialisation than pure random, no
        need to download the 5 GB BLIP-2 model, compatible with any qformer
        architecture depth since we copy only the layers that exist in both.
        """
        model = cls(cfg)
        print("Loading bert-base-uncased weights into QFormer self-attention layers...")
        from transformers import BertModel
        bert = BertModel.from_pretrained("bert-base-uncased")

        n_bert = len(bert.encoder.layer)
        n_qf   = len(model.qformer.encoder.layer)
        n_copy = min(n_bert, n_qf)

        for i in range(n_copy):
            bert_layer = bert.encoder.layer[i]
            qf_layer   = model.qformer.encoder.layer[i]

            # Self-attention weights transfer 1-to-1 (same BERT architecture)
            qf_layer.attention.load_state_dict(
                bert_layer.attention.state_dict(), strict=False
            )
            # LayerNorms also transfer
            if hasattr(qf_layer, "layernorm_before"):
                qf_layer.layernorm_before.load_state_dict(
                    bert_layer.attention.output.LayerNorm.state_dict()
                )

            # FFN weights — copy to MoE experts (both) or standard FFN
            try:
                bert_inter_w = bert_layer.intermediate.dense.weight.data
                bert_inter_b = bert_layer.intermediate.dense.bias.data
                bert_out_w   = bert_layer.output.dense.weight.data
                bert_out_b   = bert_layer.output.dense.bias.data

                if model.use_moe:
                    for expert_interm in [
                        qf_layer.intermediate_query.t_interm,
                        qf_layer.intermediate_query.sm_interm,
                    ]:
                        if expert_interm.dense.weight.shape == bert_inter_w.shape:
                            expert_interm.dense.weight.data.copy_(bert_inter_w)
                            expert_interm.dense.bias.data.copy_(bert_inter_b)
                    for expert_out in [
                        qf_layer.output_query.t_out,
                        qf_layer.output_query.sm_out,
                    ]:
                        if expert_out.dense.weight.shape == bert_out_w.shape:
                            expert_out.dense.weight.data.copy_(bert_out_w)
                            expert_out.dense.bias.data.copy_(bert_out_b)
                else:
                    if qf_layer.intermediate_query.dense.weight.shape == bert_inter_w.shape:
                        qf_layer.intermediate_query.dense.weight.data.copy_(bert_inter_w)
                        qf_layer.intermediate_query.dense.bias.data.copy_(bert_inter_b)
                    if qf_layer.output_query.dense.weight.shape == bert_out_w.shape:
                        qf_layer.output_query.dense.weight.data.copy_(bert_out_w)
                        qf_layer.output_query.dense.bias.data.copy_(bert_out_b)
            except AttributeError:
                pass  # layer structure differs — skip silently

        print(f"  Copied self-attention + FFN from {n_copy}/{n_qf} layers.")
        print("  Cross-attention layers (visual↔query) remain randomly initialised.")
        del bert
        return model

if __name__ == "__main__":
    import types
    
    cfg = types.SimpleNamespace()
    cfg.model = types.SimpleNamespace(
        qformer_name="Salesforce/blip2-opt-2.7b",
        num_t_queries=28,
        num_sm_queries=4,
        query_dim=768,
        vjepa_dim=1408
    )
    cfg.data = types.SimpleNamespace(
        max_seq_len=80
    )
    
    print("Initializing SignLanguageVideoQFormer...")
    qformer = SignLanguageVideoQFormer(cfg)
    
    # Generate mock V-JEPA video embeddings [B, N_max, 1408] with variable lengths
    B, N_max, dim = 2, 45, 1408
    s_v = torch.randn(B, N_max, dim)
    mask = torch.ones(B, N_max, dtype=torch.bool)
    mask[1, 35:] = False  # Apply padding to second sample
    
    print("\n--- Test 1: Vision-Only Forward Pass ---")
    out_vision = qformer(s_v=s_v, mask=mask)
    print(f"query_output shape: {out_vision['query_output'].shape}")
    
    # Expected total queries = 28 (temporal) + 4 (summary) = 32
    assert out_vision["query_output"].shape == (B, 32, 768), "Vision-only output shape mismatch."
    
    print("\n--- Test 2: Multimodal Forward Pass ---")
    L = 20
    text_input_ids = torch.randint(0, 30000, (B, L))
    text_attention_mask = torch.ones(B, L, dtype=torch.long)
    
    out_multi = qformer(s_v=s_v, mask=mask, text_input_ids=text_input_ids, text_attention_mask=text_attention_mask)
    print(f"query_output shape: {out_multi['query_output'].shape}")
    print(f"text_output shape: {out_multi['text_output'].shape}")
    
    assert out_multi["query_output"].shape == (B, 32, 768), "Multimodal query output shape mismatch."
    assert out_multi["text_output"].shape == (B, L, 768), "Multimodal text output shape mismatch."
    
    print("\nAll defensive checks and self-tests passed successfully.")