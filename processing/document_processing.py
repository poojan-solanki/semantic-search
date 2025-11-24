from LANGCHAIN.text_splitter import RecursiveCharacterTextSplitter, Document
from typing import List
# from LANGCHAIN.schema import Document
from pathlib import Path
import logging
import fitz


# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Document processor for PDF files"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize document processor
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        print(f"INIT: chunk_size={chunk_size}, overlap={chunk_overlap}")
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_and_process_pdfs(self, pdf_folder: Path) -> List[Document]:
        """
        Load and process all PDF files from folder
        
        Args:
            pdf_folder: Path to folder containing PDFs
            
        Returns:
            List of processed documents
        """
        documents = []
        pdf_files = list(pdf_folder.glob("*.pdf"))
        
        if not pdf_files:
            logger.warning(f"No PDF files found in {pdf_folder}")
            return documents
        
        logger.info(f"Found {len(pdf_files)} PDF files to process")
        
        for pdf_file in pdf_files:
            try:
                logger.info(f"Processing: {pdf_file.name}")
                
                # Load PDF using PyMuPDF directly (offline)
                pdf_doc = fitz.open(str(pdf_file))
                pages = []
                
                for page_num in range(len(pdf_doc)):
                    page = pdf_doc.load_page(page_num)
                    text = page.get_text()
                    
                    if text.strip():  # Only add pages with content
                        doc = Document(
                            page_content=text,
                            metadata={
                                'file_path': str(pdf_file),
                                'file_name': pdf_file.name,
                                'page_number': page_num + 1,
                                'total_pages': len(pdf_doc),
                                'source': str(pdf_file)
                            }
                        )
                        pages.append(doc)
                
                pdf_doc.close()
                
                # Split documents into chunks
                chunks = self.text_splitter.split_documents(pages)
                
                # Update chunk metadata
                for chunk in chunks:
                    chunk.metadata['chunk_id'] = f"{pdf_file.stem}_page_{chunk.metadata['page_number']}"
                
                documents.extend(chunks)
                logger.info(f"Processed {pdf_file.name}: {len(pages)} pages, {len(chunks)} chunks")
                
            except Exception as e:
                logger.error(f"Error processing {pdf_file.name}: {str(e)}")
                continue
        
        logger.info(f"Total documents processed: {len(documents)}")
        return documents
    











    