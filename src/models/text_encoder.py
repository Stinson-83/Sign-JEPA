import torch
import torch.nn as nn
import logging

try:
    from transformers import MT5EncoderModel, AutoTokenizer
except ImportError:
    raise ImportError(
        "The 'transformers' package is required for the mT5 Text Encoder. "
        "Please install it using: pip install transformers"
    )

class FrozenTextEncoder(nn.Module):
    """
    Frozen Text Encoder (f_T) for the JEPA latent-prediction objective.
    
    Uses the shared embedding layer from a pretrained MT5EncoderModel as a
    lightweight, frozen token-embedding lookup.  The sentence-level target
    embedding is obtained by attention-weighted mean pooling over the token
    embeddings (tokens inside the attention mask).

    This is intentionally *not* a full encoder stack — just the embedding
    table — keeping the target space simple and fast to evaluate.
    
    Assumed Interface from other modules:
    - `cfg`: A namespace object representing the YAML config.
        - `cfg.model.text_encoder_name` (default: 'google/mt5-base')
        - `cfg.model.text_embed_dim` (default: 768)
    - Dataset collate returns `{"text": list[str]}` which is passed directly here.
    """
    def __init__(self, cfg):
        super().__init__()
        
        self.model_name = getattr(cfg.model, "text_encoder_name", "google/mt5-base")
        self.embed_dim = getattr(cfg.model, "text_embed_dim", 768)
        
        logging.info(f"Loading frozen mT5 Text Encoder: {self.model_name}")
        
        # Load the full MT5EncoderModel just to extract the shared embedding table
        mt5 = MT5EncoderModel.from_pretrained(self.model_name)
        self.embed_layer = mt5.shared   # nn.Embedding — just the token lookup
        del mt5  # free the full encoder; we only keep the embedding table
        
        # Defensive check: Ensure the embedding dim matches the expected config
        actual_dim = self.embed_layer.embedding_dim
        assert actual_dim == self.embed_dim, \
            f"Config text_embed_dim mismatch: Expected {self.embed_dim}, got {actual_dim} from {self.model_name}"
        
        # Load the matching tokenizer (use_fast=False avoids SentencePiece→tiktoken
        # conversion failures seen with some cached mT5 snapshots)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=False)
        
        # Strictly freeze all parameters to prevent memory leaks and unintended training
        for param in self.embed_layer.parameters():
            param.requires_grad = False
            
        # Force the model into evaluation mode (disables dropout, etc.)
        self.embed_layer.eval()

    def train(self, mode: bool = True):
        """
        Override the default train() method to ensure the embedding layer
        never accidentally gets flipped back to training mode by a global model.train() call.
        """
        super().train(False)
        return self

    @property
    def device(self) -> torch.device:
        """Helper to dynamically fetch the device the embedding layer is currently residing on."""
        return self.embed_layer.weight.device

    def forward(self, text_list: list[str]) -> dict:
        """
        Extracts frozen semantic embeddings for a batch of text transcripts.
        
        Produces a sentence embedding by computing attention-weighted mean
        pooling over the mT5 shared token embeddings.  Tokens outside the
        attention mask (i.e. padding) are excluded from the mean.
        
        Args:
            text_list (list[str]): A list of raw text strings (batch size = B).
            
        Returns:
            dict: Dictionary containing:
                - 'target_embedding': The frozen sentence embeddings [B, 768]
        """
        # Defensive check
        assert isinstance(text_list, list), "Expected text_list to be a python list of strings."
        assert len(text_list) > 0, "Received an empty batch of text."
        assert isinstance(text_list[0], str), "Batch items must be strings."

        batch_size = len(text_list)

        # 1. Tokenize using the mT5 tokenizer
        tok = self.tokenizer(
            text_list, padding=True, truncation=True,
            max_length=128, return_tensors="pt",
        )
        input_ids = tok["input_ids"].to(self.device)           # [B, L]
        attention_mask = tok["attention_mask"].to(self.device)  # [B, L]

        # 2. Look up token embeddings (pure embedding, no encoder layers)
        with torch.no_grad():
            token_embeds = self.embed_layer(input_ids)  # [B, L, D]

        # 3. Attention-weighted mean pooling (exclude padding tokens)
        # Expand mask to [B, L, 1] for broadcasting
        mask_expanded = attention_mask.unsqueeze(-1).float()        # [B, L, 1]
        sum_embeds = (token_embeds * mask_expanded).sum(dim=1)     # [B, D]
        token_counts = mask_expanded.sum(dim=1).clamp(min=1e-9)    # [B, 1]
        embeddings = sum_embeds / token_counts                      # [B, D]

        # Defensive shape and validity checks
        assert embeddings.shape == (batch_size, self.embed_dim), \
            f"Expected output shape {(batch_size, self.embed_dim)}, got {embeddings.shape}"
        assert not torch.isnan(embeddings).any(), "NaN values detected in text embeddings"
        assert not embeddings.requires_grad, "Text embeddings are improperly tracking gradients"

        return {"target_embedding": embeddings}


if __name__ == "__main__":
    # --- Local Self-Test using Dummy Texts ---
    import types
    
    # Construct a mock configuration namespace
    cfg = types.SimpleNamespace()
    cfg.model = types.SimpleNamespace(
        text_encoder_name="google/mt5-base",
        text_embed_dim=768
    )
    
    print("Initializing FrozenTextEncoder (mT5 shared embeddings)...")
    text_encoder = FrozenTextEncoder(cfg)
    
    # Test text from an ISL translation perspective
    mock_batch = [
        "A man is signing hello and welcome.",
        "The boy is playing football in the field.",
        "She is expressing gratitude to the teacher.",
        "A short video of a dog running."
    ]
    
    print(f"Input batch size: {len(mock_batch)}")
    
    print("\n--- Running Forward Pass ---")
    # Execute the forward pass
    output = text_encoder(mock_batch)
    
    target_emb = output["target_embedding"]
    print(f"Target embedding shape: {target_emb.shape}")
    
    # Assertions
    assert target_emb.shape == (4, 768), "Target embedding shape mismatch."
    assert not target_emb.requires_grad, "Gradient tracking is erroneously active."
    
    # Test the train() override safety
    text_encoder.train()
    assert not text_encoder.embed_layer.training, "train() override failed: Embed layer is in training mode!"
    
    print("\nAll defensive checks and self-tests passed successfully.")