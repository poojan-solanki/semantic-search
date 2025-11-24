from abstract_class.embedding_model import EmbeddingModel
import logging
import torch
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GemmaEmbeddings(EmbeddingModel):
    """Gemma 300M embedding model implementation"""
    
    def __init__(self, model_path: str, batch_size: int, device: str = "cpu"):
        """
        Initialize Gemma embeddings
        
        Args:
            model_path: Path to locally downloaded Gemma model
            device: Device to run model on ('cpu' or 'cuda')
            batch_size: Batch size for processing multiple texts
        """
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.batch_size = batch_size
        
        logger.info(f"Loading Gemma model from {model_path} on {self.device}")
        
        # Load tokenizer and model with offline settings
        # self.tokenizer = AutoTokenizer.from_pretrained(
        #     model_path, 
        #     local_files_only=True,
        #     trust_remote_code=True
        # )
        
        self.model = SentenceTransformer(
            model_path, 
            local_files_only=True,
            trust_remote_code=True
        )
        
        self.model.to(self.device)
        self.model.eval()
        
        # # Add padding token if not present
        # if self.tokenizer.pad_token is None:
        #     self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # # Get embedding dimension
        # with torch.no_grad():
        #     dummy_input = self.tokenizer("test", return_tensors="pt").to(self.device)
        #     dummy_output = self.model(**dummy_input)
        #     self.embedding_dim = dummy_output.last_hidden_state.shape[-1]
        
        logger.info(f"Embedding Gemma loaded")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents in batches"""
        # embeddings = []
        
        # for i in range(0, len(texts), self.batch_size):
        #     batch_texts = texts[i:i + self.batch_size]
        #     batch_embeddings = self._embed_batch(batch_texts)
        #     embeddings.extend(batch_embeddings)
        embeddings = self.model.encode_document(texts)
        
        return embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query"""
        return self._embed_batch([text])[0]
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings"""
        return self.embedding_dim
    
    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts"""
        # Tokenize batch
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(self.device)
        
        # Generate embeddings
        with torch.no_grad():
            outputs = self.model(**inputs)
            # Use mean pooling of last hidden state
            embeddings = outputs.last_hidden_state.mean(dim=1)
        
        # Convert to numpy and normalize
        embeddings = embeddings.cpu().numpy()
        
        # L2 normalize each embedding
        normalized_embeddings = []
        for embedding in embeddings:
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            normalized_embeddings.append(embedding.tolist())
        
        return normalized_embeddings