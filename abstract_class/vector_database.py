from abc import ABC, abstractmethod
from typing import List
from LANGCHAIN.schema import Document


class VectorDatabase(ABC):
    """Abstract base class for vector databases"""
    
    @abstractmethod
    def add_documents(self, documents: List[Document], embeddings: List[List[float]]):
        """Add documents with their embeddings to the database"""
        pass
    
    @abstractmethod
    def similarity_search(self, query_embedding: List[float], k: int = 5) -> List[tuple]:
        """Search for similar documents"""
        pass
    
    @abstractmethod
    def persist(self):
        """Persist the database to disk"""
        pass
    
    @abstractmethod
    def load(self) -> bool:
        """Load the database from disk"""
        pass