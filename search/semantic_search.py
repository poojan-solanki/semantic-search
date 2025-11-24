from abstract_class.vector_database import VectorDatabase
from processing.document_processing import DocumentProcessor
from pathlib import Path
from typing import List
from search_result.search_result import SearchResult
import json

import logging


# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PDFSemanticSearch:
    """Main PDF Semantic Search system"""
    
    def __init__(
        self,
        pdf_folder: str,
        vector_db: VectorDatabase,
        document_processor: DocumentProcessor
    ):
        """
        Initialize the PDF Semantic Search system
        
        Args:
            pdf_folder: Path to folder containing PDF files
            embedding_model: Embedding model instance
            vector_db: Vector database instance
            document_processor: Document processor instance
        """
        self.pdf_folder = Path(pdf_folder)
        self.vector_db = vector_db
        self.document_processor = document_processor
    
    def index_pdfs(self, force_reindex: bool = False):
        """
        Index all PDF files in the folder
        
        Args:
            force_reindex: Whether to force reindexing even if DB exists
        """
        if not force_reindex and self.vector_db.load():
            logger.info("Using existing vector database. Use --force-reindex to rebuild.")
            return
        
        logger.info("Starting PDF indexing...")
        
        # Process PDFs
        documents = self.document_processor.load_and_process_pdfs(self.pdf_folder)
        
        if not documents:
            logger.error("No documents were processed. Indexing failed.")
            return
        
        logger.info("Generating embeddings...")
        
        # Generate embeddings for all documents
        # texts = [doc.page_content for doc in documents]
        # embeddings = self.embedding_model.embed_documents(texts)
        
        # Add to vector database
        self.vector_db.add_documents(documents)
        self.vector_db.persist()
        
        logger.info("PDF indexing completed successfully!")
    
    def search(self, query: str, k: int = 5) -> List[SearchResult]:
        """
        Perform semantic search
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of search results
        """
        if not self.vector_db.load():
            logger.error("No vector database found. Please run indexing first.")
            return []
        
        logger.info(f"Searching for: '{query}'")
        
        # Generate query embedding
        # query_embedding = self.embedding_model.embed_query(query)
        
        # Perform similarity search
        response = self.vector_db.similarity_search(query, k=k)
        
        return response
    
    
        # Format results
        # search_results = []
        # for doc, score in results:
        #     result = SearchResult(
        #         content=doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
        #         file_name=doc.metadata.get('file_name', 'Unknown'),
        #         file_path=doc.metadata.get('file_path', 'Unknown'),
        #         page_number=doc.metadata.get('page_number', 1),
        #         similarity_score=score,
        #         chunk_id=doc.metadata.get('chunk_id', 'Unknown'),
        #         metadata=doc.metadata
        #     )
        #     search_results.append(result)
        
        
        # return search_results
    
    def print_search_results(self, results: List[SearchResult]):
        """Pretty print search results"""
        # if not results:
        #     print("No results found.")
        #     return
        
        # print(f"\n{'='*80}")
        # print(f"SEARCH RESULTS ({len(results)} matches)")
        # print(f"{'='*80}")
        
        # for i, result in enumerate(results, 1):
        #     print(f"\n[{i}] File: {result.file_name}")
        #     print(f"    Path: {result.file_path}")
        #     print(f"    Page: {result.page_number}")
        #     print(f"    Similarity: {result.similarity_score:.3f}")
        #     print(f"    Content Preview: {result.content}")
        #     print("-" * 80)

        # for idx, result in enumerate(results, start=1):
        #     print(f"\nResult {idx}")
        #     print("-" * 70)
        #     print(json.dumps(result, indent=4, ensure_ascii=False))
        #     print()

        formatted = []
        for doc, score in results:
            formatted.append({
                "score": score,
                "file_path": doc.metadata.get("file_path"),
                "page_number": doc.metadata.get("page_number"),
                "chunk_id": doc.metadata.get("chunk_id"),
                "page_content": doc.page_content
            })

        print(json.dumps(formatted, indent=4))

        
