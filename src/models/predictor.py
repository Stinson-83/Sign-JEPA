# src/models/predictor.py
import torch
import torch.nn as nn


class JEPAPredictor(nn.Module):
    """
    JEPA latent-prediction head (ψ).

    Maps the Q-Former's query outputs into the frozen text encoder's embedding
    space, producing Ŝ_Y for the JEPA loss ‖Ŝ_Y − S_Y‖².

    Input:  query_output [B, K, query_dim]   from SignLanguageVideoQFormer
    Output: s_y_hat      [B, text_embed_dim]  to compare against FrozenTextEncoder

    The Q-Former emits K = num_t + num_sm query tokens. By default this head reads
    only the *summary* queries (positions [num_t:]) — they are designed to carry a
    holistic, sentence-level representation, which is exactly what we regress toward
    the sentence-level text embedding. Set predictor_pool_source="all" to use every
    query instead.

    Assumed config fields (with defaults):
        cfg.model.query_dim              (768)   — Q-Former hidden dim
        cfg.model.text_embed_dim         (768)   — must match FrozenTextEncoder
        cfg.model.num_t_queries          (64)    — temporal query count
        cfg.model.num_sm_queries         (4)     — summary query count
        cfg.model.predictor_hidden_dim   (1536)  — MLP hidden width
        cfg.model.predictor_layers       (2)     — number of MLP linear layers
        cfg.model.predictor_pool_source  ("summary" | "all")
        cfg.model.predictor_pool_type    ("mean" | "attention")
    """

    def __init__(self, cfg):
        super().__init__()

        self.query_dim = getattr(cfg.model, "query_dim", 768)
        self.text_embed_dim = getattr(cfg.model, "text_embed_dim", 768)
        self.num_t = getattr(cfg.model, "num_t_queries", 28)
        self.num_sm = getattr(cfg.model, "num_sm_queries", 4)

        self.pool_source = getattr(cfg.model, "predictor_pool_source", "summary")
        self.pool_type = getattr(cfg.model, "predictor_pool_type", "mean")

        hidden_dim = getattr(cfg.model, "predictor_hidden_dim", self.query_dim * 2)
        num_layers = getattr(cfg.model, "predictor_layers", 2)

        assert self.pool_source in ("summary", "all"), \
            f"predictor_pool_source must be 'summary' or 'all', got {self.pool_source}"
        assert self.pool_type in ("mean", "attention"), \
            f"predictor_pool_type must be 'mean' or 'attention', got {self.pool_type}"

        # optional learnable attention pooling: a single query reads over the selected tokens
        if self.pool_type == "attention":
            self.pool_query = nn.Parameter(torch.zeros(1, 1, self.query_dim))
            self.pool_query.data.normal_(mean=0.0, std=0.02)
            self.pool_attn = nn.MultiheadAttention(
                embed_dim=self.query_dim, num_heads=8, batch_first=True
            )

        # MLP: query_dim → hidden → ... → text_embed_dim
        layers = []
        in_dim = self.query_dim
        for _ in range(max(num_layers - 1, 0)):
            layers += [nn.Linear(in_dim, hidden_dim), nn.GELU()]
            in_dim = hidden_dim
        layers += [nn.Linear(in_dim, self.text_embed_dim)]
        self.mlp = nn.Sequential(*layers)

    def _select(self, query_output: torch.Tensor) -> torch.Tensor:
        """Pick which query tokens feed the prediction. -> [B, K_sel, query_dim]"""
        if self.pool_source == "summary":
            sel = query_output[:, self.num_t:, :]            # [B, num_sm, D]
            assert sel.size(1) == self.num_sm, (
                f"Expected {self.num_sm} summary queries at [num_t:], "
                f"got {sel.size(1)}. Check num_t_queries / num_sm_queries vs the Q-Former."
            )
            return sel
        return query_output                                  # [B, K, D]

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        """Collapse the token axis. [B, K_sel, D] -> [B, D]"""
        if self.pool_type == "mean":
            return x.mean(dim=1)
        # attention pooling
        B = x.size(0)
        q = self.pool_query.expand(B, -1, -1)                # [B, 1, D]
        pooled, _ = self.pool_attn(q, x, x)                  # [B, 1, D]
        return pooled.squeeze(1)                             # [B, D]

    def forward(self, query_output: torch.Tensor) -> torch.Tensor:
        """
        Args:
            query_output: [B, K, query_dim] from the Q-Former
        Returns:
            s_y_hat: [B, text_embed_dim] — predicted text embedding (UNnormalized;
                     the JEPA loss decides whether to normalize for cosine vs MSE)
        """
        assert query_output.dim() == 3, \
            f"Expected query_output [B, K, D], got {query_output.dim()}D"
        assert query_output.size(-1) == self.query_dim, \
            f"Expected last dim {self.query_dim}, got {query_output.size(-1)}"

        selected = self._select(query_output)                # [B, K_sel, D]
        pooled = self._pool(selected)                        # [B, D]
        s_y_hat = self.mlp(pooled)                           # [B, text_embed_dim]

        assert s_y_hat.shape == (query_output.size(0), self.text_embed_dim), \
            f"Expected output [{query_output.size(0)}, {self.text_embed_dim}], got {tuple(s_y_hat.shape)}"
        return s_y_hat


if __name__ == "__main__":
    import types

    cfg = types.SimpleNamespace()
    cfg.model = types.SimpleNamespace(
        query_dim=768,
        text_embed_dim=768,
        num_t_queries=64,
        num_sm_queries=4,
        predictor_hidden_dim=1536,
        predictor_layers=2,
        predictor_pool_source="summary",
        predictor_pool_type="mean",
    )

    B, K, D = 2, 68, 768                                     # K = 64 + 4, matches Q-Former
    query_output = torch.randn(B, K, D)

    print("--- Test 1: summary + mean pooling ---")
    predictor = JEPAPredictor(cfg)
    s_y_hat = predictor(query_output)
    print(f"s_y_hat shape: {tuple(s_y_hat.shape)}")          # (2, 768)
    assert s_y_hat.shape == (B, 768)

    print("\n--- Test 2: all queries + attention pooling ---")
    cfg.model.predictor_pool_source = "all"
    cfg.model.predictor_pool_type = "attention"
    predictor2 = JEPAPredictor(cfg)
    s_y_hat2 = predictor2(query_output)
    print(f"s_y_hat shape: {tuple(s_y_hat2.shape)}")         # (2, 768)
    assert s_y_hat2.shape == (B, 768)

    # gradient sanity: predictor IS trainable (unlike the frozen text encoder)
    assert all(p.requires_grad for p in predictor.parameters())
    print("\nAll checks passed.")