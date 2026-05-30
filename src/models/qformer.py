import torch
import torch.nn as nn
from transformers import Blip2Config, Blip2QFormerModel
from transformers.models.blip_2.modeling_blip_2 import Blip2QFormerIntermediate, Blip2QFormerOutput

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
        
        blip2_config = Blip2Config.from_pretrained(self.qformer_name)
        qformer_config = blip2_config.qformer_config
        
        assert qformer_config.encoder_hidden_size == self.vjepa_dim, \
            f"Encoder dim mismatch: Expected {self.vjepa_dim}, got {qformer_config.encoder_hidden_size}"

        # Temporal Positional Embeddings: Critical for understanding the temporal ordering of clips
        self.temporal_pos_embed = nn.Parameter(torch.zeros(1, self.max_video_len, self.vjepa_dim))
        self.temporal_pos_embed.data.normal_(mean=0.0, std=0.02)
        
        # BLIP-2 Q-Former Backbone
        self.qformer = Blip2QFormerModel(qformer_config)
        
        # Simplify MoE Experts: Keep only temporal and summary experts
        for layer in self.qformer.encoder.layer:
            layer.intermediate_query = QueryMoEIntermediate(qformer_config, self.num_t, self.num_sm)
            layer.output_query = QueryMoEOutput(qformer_config, self.num_t, self.num_sm)
        
        # Combined learnable query tokens (Temporal + Summary)
        self.query_tokens = nn.Parameter(torch.zeros(1, self.total_queries, self.query_dim))
        self.query_tokens.data.normal_(mean=0.0, std=qformer_config.initializer_range)

    def forward(
        self,
        s_v: torch.Tensor,
        mask: torch.Tensor,
        text_input_ids: torch.Tensor = None,
        text_attention_mask: torch.Tensor = None,
        full_attn_mask: torch.Tensor = None,
        return_dict: bool = True
    ) -> dict | tuple:
        """
        Args:
            s_v:               [B, N_max, 1408] — temporal clip embeddings
            mask:              [B, N_max] bool  — True = real clip, False = padding
            text_input_ids:    [B, L] optional  — text token IDs for VTM / VTG
            text_attention_mask: [B, L] optional — text padding mask (ignored when
                               full_attn_mask is provided)
            full_attn_mask:    [B, Q+L, Q+L] optional — pre-built self-attention mask
                               for the combined query+text sequence.  Pass this for VTG
                               (causal) and VTM (bidirectional with query→text blocked)
                               instead of the plain text padding mask.  HF handles both
                               2-D and 3-D attention_mask inputs natively.
        Returns:
            dict containing:
                - query_output: [B, Q, 768]
                - text_output:  [B, L, 768] (only when text_input_ids is provided)
        """
        assert s_v.dim() == 3, f"Expected s_v 3D [B, N, 1408], got {s_v.dim()}D"
        assert mask.dim() == 2, f"Expected mask 2D [B, N], got {mask.dim()}D"
        assert not torch.isnan(s_v).any(), "NaN values detected in visual embeddings"

        B, N, _ = s_v.shape
        
        # 1. Add Temporal Positional Embeddings
        # Ensure we don't exceed max_video_len defined during initialization
        seq_len = min(N, self.max_video_len)
        
        # Truncate inputs if they exceed max_seq_len (should be handled by collate, but defensive here)
        s_v = s_v[:, :seq_len, :]
        mask = mask[:, :seq_len]
        
        # Apply temporal positional embeddings
        s_v = s_v + self.temporal_pos_embed[:, :seq_len, :]
        
        # 2. Directly use s_v as encoder hidden states
        # The attentive pooling module is removed as there are no patch-level spatial tokens anymore
        encoder_hidden_states = s_v
        
        # 3. Standard HF-compatible Cross-Attention Masking
        # Removed custom 3D routing mask. Now all queries attend to all valid temporal clip embeddings.
        # Expects: [B, N] where True (or 1) = valid clip, False (or 0) = padding
        encoder_attention_mask = mask.long()
        
        query_embeds = self.query_tokens.expand(B, -1, -1)
        
        # 4. Forward pass through modified Q-Former
        # When full_attn_mask is provided (VTG causal / VTM bidirectional-blocked),
        # pass it directly as attention_mask.  HF accepts [B, Q+L, Q+L] natively.
        # Otherwise fall back to the standard [B, L] text padding mask.
        self_attn_mask = full_attn_mask if full_attn_mask is not None else text_attention_mask
        outputs = self.qformer(
            query_embeds=query_embeds,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            input_ids=text_input_ids,
            attention_mask=self_attn_mask,
            return_dict=True,
        )
        
        # Extract query outputs: [B, Q, 768]
        query_output = outputs.last_hidden_state[:, :self.total_queries, :]
        
        result = {
            "query_output": query_output,
        }
        
        if text_input_ids is not None:
            text_output = outputs.last_hidden_state[:, self.total_queries:, :]
            result["text_output"] = text_output
            
        if not return_dict:
            return (result["query_output"], result.get("text_output", None))
            
        return result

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