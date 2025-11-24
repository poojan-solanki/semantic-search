from abstract_class.vector_database import VectorDatabase
from abstract_class.embedding_model import EmbeddingModel
from pathlib import Path
import weaviate
from weaviate.classes.config import Configure, DataType, Property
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

class WeaviateVectorDB(VectorDatabase):
    """Weaviate implementation of vector database"""

    def __init__(self, collection_name: str = "pdf_collection"):
        """
        Initialize Weaviate
        
        Args:
            collection_name: Name of the collection
        """
        
        self.collection_name = collection_name
        self.client = None
        self.collection = None

    def _initialize_client(self):
        """Initialize Weaviate client with offline settings"""
        
        # Create client with offline settings
        self.client = weaviate.connect_to_local(port=1080, grpc_port=50052)

    def add_documents(self, documents: List[Document]):
        """Add documents with their embeddings to Weaviate"""
        if not documents:
            return
        
        if not self.client.is_live():
            self._initialize_client()

        # Create or get Collaction
        if self.client.collections.exists(self.collection_name):
            self.collection = self.client.collections.get(self.collection_name)
            logger.info(f"Using existing collection: {self.collection_name}")
        else:
            self.collection = self.client.collections.create(
                name=self.collection_name,
                properties=[
                    Property(name='page_content', data_type=DataType.TEXT),
                    Property(name="file_path", data_type=DataType.TEXT),
                    Property(name="file_name", data_type=DataType.TEXT),
                    Property(name="page_number", data_type=DataType.INT),
                    Property(name="total_pages", data_type=DataType.INT),
                    Property(name="source", data_type=DataType.TEXT),
                    # Property(name=chunck)
                    ],
                vector_config = Configure.Vectors.text2vec_transformers(name="text_vector", source_properties=["text"])
            )
            
            logger.info(f"Created new collection: {self.collection_name}")
        
        with self.collection.batch.fixed_size(batch_size=200) as batch:
            for doc in documents:
                batch.add_object(properties={
                    "page_content": doc.page_content,
                    "file_path": doc.metadata["file_path"],
                    "file_name": doc.metadata["file_name"],
                    "page_number": doc.metadata["page_number"],
                    "total_pages": doc.metadata["total_pages"],
                    "source": doc.metadata["source"],
                })
                if batch.number_errors > 10:
                    print("Batch import stopped due to excessive errors.")
                    break

        failed_objects = self.collection.batch.failed_objects
        if failed_objects:
            print(f"Number of failed imports: {len(failed_objects)}")
            print(f"First failed object: {failed_objects[0]}")
            print('\nYou can see more by running "collection.batch.failed_objects".')

        self.client.close()
        logger.info(f"Added {len(documents)} documents to ChromaDB")

    def similarity_search(self, query: str, k: int = 5) -> List[tuple]:
        """Search for similar documents in Weaviate"""
        if not self.collection:
            return []
        
        if not self.client.is_live():
            self._initialize_client()
        
        response = self.collection.query.hybrid(query=query, limit=k, alpha=0.7)
        self.client.close()

        results = [
            { 
                "file_name": obj.properties['file_name'], 
                "file_path": obj.properties['file_path'],
                "page_number":obj.properties['page_number'],
                "source": obj.properties['source'],
                "total_pages":obj.properties['total_pages'],
                "pdf_content":obj.properties['page_content']
            } 
            for obj in response.objects
        ]
        return results
    
    def persist(self):
        """Weaviate persists automatically"""
        pass

    def load(self) -> bool:
        """Load existing Weaviate collection"""

        if self.client is None or not self.client.is_live():
            self._initialize_client()

        if self.client.collections.exists(self.collection_name):
            self.collection = self.client.collections.get(self.collection_name)
            logger.info(f"Loaded existing collection: {self.collection_name}")
            return True
        else:
            logger.info(f"No collection named {self.collection_name}.")

        self.client.close()




           