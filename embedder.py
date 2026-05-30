import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Union

class Embedder:
    """Generates embeddings for semantic search."""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """Initialize with a lightweight, fast model."""
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.dimension = 384  # all-MiniLM-L6-v2 dimension
        print(f"Model loaded. Embedding dimension: {self.dimension}")
    
    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        if not text:
            text = "empty"
        return self.model.encode(text, normalize_embeddings=True)
    
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for multiple texts."""
        return self.model.encode(texts, normalize_embeddings=True)
    
    def embed_node(self, node: dict) -> np.ndarray:
        """Generate a rich embedding for a graph node."""
        # Combine multiple fields for better semantic understanding
        text_parts = []
        
        if node.get('name'):
            text_parts.append(node['name'])
        
        if node.get('type'):
            text_parts.append(f"Type: {node['type']}")
        
        if node.get('summary'):
            text_parts.append(node['summary'])
        
        # Add key metadata
        if node.get('metadata'):
            meta = node['metadata']
            if isinstance(meta, dict):
                if 'docstring' in meta and meta['docstring']:
                    text_parts.append(meta['docstring'][:300])
                if 'decorators' in meta and meta['decorators']:
                    text_parts.append(f"Decorators: {', '.join(meta['decorators'])}")
        
        combined_text = ' | '.join(text_parts)
        return self.embed_text(combined_text)
    
    def similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Calculate cosine similarity between two embeddings."""
        return float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))