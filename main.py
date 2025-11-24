import os
import argparse
# Core dependencies
# from transformers import logging as transformers_logging
import logging

from abstract_class.embedding_model import EmbeddingModel
from abstract_class.vector_database import VectorDatabase
# from embeddings.gemma_embedder import GemmaEmbeddings
from vector_database.chroma_vectordb import ChromaVectorDB
# from vector_database.weaviate_vectordb import WeaviateVectorDB
from processing.document_processing import DocumentProcessor
from search.semantic_search import PDFSemanticSearch
from embeddings.llamacpp_gemma_embedder import LlamacppEmbeddings

# Disable transformers logging and telemetry
# transformers_logging.set_verbosity_error()
# os.environ['TRANSFORMERS_OFFLINE'] = '1'
# os.environ['HF_HUB_OFFLINE'] = '1'
# os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# Disable ChromaDB telemetry
os.environ['ANONYMIZED_TELEMETRY'] = 'False'

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# def create_gemma_embedding_model(model_path: str, batch_size: int, device: str = "cpu") -> EmbeddingModel:
#     """Factory function to create Gemma embedding model"""
#     return GemmaEmbeddings(model_path=model_path, batch_size=batch_size, device=device)

def create_chroma_vector_db(db_path: str, embedding_model: EmbeddingModel) -> VectorDatabase:
    """Factory function to create ChromaDB vector database"""
    return ChromaVectorDB(db_path, embedding_model)

# def create_weaviate_vector_db():
#     """Factory function to create WeaviateDB vector database"""
#     return WeaviateVectorDB()

def create_document_processor(chunk_size: int = 1000, chunk_overlap: int = 200) -> DocumentProcessor:
    """Factory function to create document processor"""
    return DocumentProcessor(chunk_size, chunk_overlap)
def create_llamacpp_embedding_model(host:str, port:int, batch_size:int):
    return LlamacppEmbeddings(host=host, port=port, batch_size=batch_size)

def main():
    parser = argparse.ArgumentParser(description="Offline PDF Semantic Search")
    parser.add_argument("--pdf-folder", required=True, help="Path to folder containing PDF files")
    parser.add_argument("--gemma-model-path", default = "google/embeddinggemma-300m", help="Path to locally downloaded Gemma model")
    parser.add_argument("--db-path", default="./chroma_db", help="Path to vector database storage")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Device to run model on")
    parser.add_argument("--index", action="store_true", help="Index PDF files")
    parser.add_argument("--force-reindex", action="store_true", help="Force reindexing even if DB exists")
    parser.add_argument("--search", type=str, help="Search query")
    parser.add_argument("--top-k", type=int, default=10, help="Number of top results to return")
    parser.add_argument("--chunk-size", type=int, default=300, help="Text chunk size")
    parser.add_argument("--chunk-overlap", type=int, default=100, help="Chunk overlap size")
    parser.add_argument("--batch-size", type=int, default=32, help="Natch site to generate embeddings. Default 32")
    parser.add_argument("--host", default="127.0.0.1", help="Llama.cpp server host")
    parser.add_argument("--port", type=int, required=True, help="Llama.cpp server port")
    args = parser.parse_args()
    
    # Create components using factory functions 
    # embedding_model = create_gemma_embedding_model(model_path=args.gemma_model_path, batch_size=args.batch_size, device=args.device)
    embedding_model = create_llamacpp_embedding_model(host=args.host, port=args.port, batch_size=args.batch_size)
    vector_db = create_chroma_vector_db(args.db_path, embedding_model)
    # weaviate_vector_db = create_weaviate_vector_db()
    
    document_processor = create_document_processor(args.chunk_size, args.chunk_overlap)
    
    # Initialize the search system
    search_system = PDFSemanticSearch(
        pdf_folder=args.pdf_folder,
        vector_db=vector_db,
        document_processor=document_processor
    )
    
    if args.index:
        search_system.index_pdfs(force_reindex=args.force_reindex)
    
    if args.search:
        results = search_system.search(args.search, k=args.top_k)
        search_system.print_search_results(results)
    
    # Interactive search mode
    if not args.search and not args.index:
        print("PDF Semantic Search - Interactive Mode (Offline)")
        print("Type 'quit' to exit")
        
        while True:
            query = input("\nEnter search query: ").strip()
            if query.lower() in ['quit', 'exit', 'q']:
                break
            
            if query:
                results = search_system.search(query, k=args.top_k)
                search_system.print_search_results(results)

if __name__ == "__main__":
    main()