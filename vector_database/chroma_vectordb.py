from abstract_class.vector_database import VectorDatabase
from abstract_class.embedding_model import EmbeddingModel
from pathlib import Path
import chromadb
from chromadb.config import Settings
from typing import List
from LANGCHAIN.schema import Document
import logging
import os
import hashlib

# Disable ChromaDB telemetry
os.environ['ANONYMIZED_TELEMETRY'] = 'False'

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ChromaVectorDB(VectorDatabase):
    """ChromaDB implementation of vector database"""
    
    def __init__(self, db_path: str, embedding_model: EmbeddingModel, collection_name: str = "pdf_collection"):
        """
        Initialize ChromaDB
        
        Args:
            db_path: Path to store the database
            collection_name: Name of the collection
        """
        self.db_path = Path(db_path)
        self.collection_name = collection_name
        self.client = None
        self.collection = None
        self.embedding_model = embedding_model
        
        # Create offline ChromaDB client
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize ChromaDB client with offline settings"""
        self.db_path.mkdir(parents=True, exist_ok=True)
        
        # Create client with offline settings
        self.client = chromadb.PersistentClient(
            path=str(self.db_path),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
    
    def add_documents(self, documents: List[Document]):
        """Add documents with their embeddings to ChromaDB"""
        if not documents:
            return
        
        # Create or get collection
        try:
            self.collection = self.client.get_collection(self.collection_name)
            logger.info(f"Using existing collection: {self.collection_name}")
        except (ValueError, Exception) as e:
            if "does not exist" in str(e).lower() or "not found" in str(e).lower():
                self.collection = self.client.create_collection(
                    name=self.collection_name,
                    metadata={"description": "PDF document embeddings"}
                )
                logger.info(f"Created new collection: {self.collection_name}")
        
        # Generate Embeddings
        texts = [doc.page_content for doc in documents]
        embeddings = self.embedding_model.embed_documents(texts=texts)
        
        # Prepare data for ChromaDB
        ids = []
        metadatas = []
        # documents_text = []
        
        for i, doc in enumerate(documents):
            doc_id = self._generate_doc_id(doc)
            ids.append(doc_id)
            metadatas.append(doc.metadata)
            # documents_text.append(doc.page_content)
        
        # Add to collection
        self.collection.add(
            embeddings=embeddings,
            # documents=documents_text,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        logger.info(f"Added {len(documents)} documents to ChromaDB")
    
    def similarity_search(self, query: str, k: int = 5) -> List[tuple]:
        """Search for similar documents in ChromaDB"""
        if not self.collection:
            return []
        
        # Generate query embedding
        query_embedding = self.embedding_model.embed_query(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k
        )
        
        # Convert ChromaDB results to (document, score) tuples
        search_results = []
        
        if results['documents'] and results['documents'][0]:
            for i in range(len(results['documents'][0])):
                doc = Document(
                    page_content=results['documents'][0][i],
                    metadata=results['metadatas'][0][i] if results['metadatas'][0] else {}
                )
                # ChromaDB returns distances, convert to similarity scores
                distance = results['distances'][0][i] if results['distances'][0] else 1.0
                similarity_score = 1 / (1 + distance)  # Convert distance to similarity
                
                search_results.append((doc, similarity_score))
        
        return search_results
    
    def persist(self):
        """ChromaDB persists automatically"""
        pass
    
    def load(self) -> bool:
        """Load existing ChromaDB collection"""
        try:
            if self.client is None:
                self._initialize_client()
            
            self.collection = self.client.get_collection(self.collection_name)
            logger.info(f"Loaded existing collection: {self.collection_name}")
            return True
        except (ValueError, Exception) as e:
            # ChromaDB can throw different exceptions for missing collections
            logger.info(e)
            return False
    
    def _generate_doc_id(self, document: Document) -> str:
        """Generate a unique ID for a document"""
        content_hash = hashlib.md5(document.page_content.encode()).hexdigest()
        file_name = document.metadata.get('file_name', 'unknown')
        page_num = document.metadata.get('page_number', 0)
        return f"{file_name}_{page_num}_{content_hash[:8]}"