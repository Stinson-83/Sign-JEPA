import torch
import torch.nn as nn
import logging

# We attempt to import sentence_transformers, but provide a clear error message
# if it is missing, as this is a common research environment issue.
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    raise ImportError(
        "The 'sentence-transformers' package is required for the Text Encoder. "
        "Please install it using: pip install sentence-transformers"
    )

class FrozenTextEncoder(nn.Module):
    """
    Frozen Text Encoder (f_T) for the JEPA latent-prediction objective.
    
    This module uses a pretrained SentenceTransformer to encode raw English 
    transcripts into a dense semantic embedding space. It serves as the regression 
    target for the JEPAPredictor.
    
    Assumed Interface from other modules:
    - `cfg`: A namespace object representing the YAML config.
        - `cfg.model.text_encoder_name` (default: 'sentence-transformers/all-mpnet-base-v2')
        - `cfg.model.text_embed_dim` (default: 768)
    - Dataset collate returns `{"text": list[str]}` which is passed directly here.
    """
    def __init__(self, cfg):
        super().__init__()
        
        self.model_name = getattr(cfg.model, "text_encoder_name", "sentence-transformers/all-mpnet-base-v2")
        self.embed_dim = getattr(cfg.model, "text_embed_dim", 768)
        
        logging.info(f"Loading frozen Text Encoder: {self.model_name}")
        
        # Load the base SentenceTransformer
        self.model = SentenceTransformer(self.model_name)
        
        # Defensive check: Ensure the loaded model actually outputs the expected dimension
        actual_dim = self.model.get_sentence_embedding_dimension()
        assert actual_dim == self.embed_dim, \
            f"Config text_embed_dim mismatch: Expected {self.embed_dim}, got {actual_dim} from {self.model_name}"
        
        # Strictly freeze all parameters to prevent memory leaks and unintended training
        for param in self.model.parameters():
            param.requires_grad = False
            
        # Force the model into evaluation mode (disables dropout, etc.)
        self.model.eval()

    def train(self, mode: bool = True):
        """
        Override the default train() method to ensure the underlying SentenceTransformer
        never accidentally gets flipped back to training mode by a global model.train() call.
        """
        super().train(False)
        return self

    @property
    def device(self) -> torch.device:
        """Helper to dynamically fetch the device the model is currently residing on."""
        return next(self.model.parameters()).device

    def forward(self, text_list: list[str]) -> dict:
        """
        Extracts frozen semantic embeddings for a batch of text transcripts.
        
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

        # 1. Tokenize using the model's internal tokenizer.
        # This outputs a dictionary of PyTorch tensors (input_ids, attention_mask, etc.)
        features = self.model.tokenize(text_list)
        
        # 2. Move tokenized features to the exact same device as the model weights
        features = {k: v.to(self.device) for k, v in features.items()}
        
        # 3. Perform a pure PyTorch forward pass without tracking gradients.
        # Using pure PyTorch rather than self.model.encode() avoids multiprocessing 
        # bottlenecks inside the fast training loop.
        with torch.no_grad():
            output_features = self.model(features)
            
        # 4. Extract the final pooled embedding
        embeddings = output_features['sentence_embedding']
        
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
        text_encoder_name="sentence-transformers/all-mpnet-base-v2",
        text_embed_dim=768
    )
    
    print("Initializing FrozenTextEncoder...")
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
    assert not text_encoder.model.training, "train() override failed: Model is in training mode!"
    
    print("\nAll defensive checks and self-tests passed successfully.")