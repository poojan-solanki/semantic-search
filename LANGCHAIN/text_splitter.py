"""
Standalone implementation of RecursiveCharacterTextSplitter
Extracted from LangChain to avoid the full dependency
"""
from typing import List, Callable, Optional, Any, Iterable
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class Document:
    """
    Mimics langchain.schema.document.Document.
    Stores text content and associated metadata.
    """
    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class RecursiveCharacterTextSplitter:
    """
    Split text by recursively trying different separators.
    
    Splits text into chunks by trying a list of separators in order,
    recursively splitting on each separator until chunks are small enough.
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        length_function: Callable[[str], int] = len,
        separators: Optional[List[str]] = None,
        keep_separator: bool = True,
    ):
        """
        Initialize the text splitter.
        
        Args:
            chunk_size: Maximum size of chunks
            chunk_overlap: Overlap in characters between chunks
            length_function: Function to measure text length
            separators: List of separators to split on, in order of preference
            keep_separator: Whether to keep the separator in the chunks
        """
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._length_function = length_function
        self._keep_separator = keep_separator
        self._separators = separators or ["\n\n", "\n", " ", ""]
    
    def split_text(self, text: str) -> List[str]:
        """
        Split text into chunks.
        
        Args:
            text: Text to split
            
        Returns:
            List of text chunks
        """
        return self._split_text(text, self._separators)
    
    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """
        Recursively split text using separators.
        
        Args:
            text: Text to split
            separators: List of separators to try
            
        Returns:
            List of text chunks
        """
        final_chunks = []
        
        # Get the separator to use
        separator = separators[-1]
        new_separators = []
        
        for i, sep in enumerate(separators):
            if sep == "":
                separator = sep
                break
            if sep in text:
                separator = sep
                new_separators = separators[i + 1:]
                break
        
        # Split the text
        splits = self._split_by_separator(text, separator)
        
        # Merge splits into chunks
        good_splits = []
        for s in splits:
            if self._length_function(s) < self._chunk_size:
                good_splits.append(s)
            else:
                if good_splits:
                    merged = self._merge_splits(good_splits, separator)
                    final_chunks.extend(merged)
                    good_splits = []
                
                if not new_separators:
                    final_chunks.append(s)
                else:
                    other_chunks = self._split_text(s, new_separators)
                    final_chunks.extend(other_chunks)
        
        if good_splits:
            merged = self._merge_splits(good_splits, separator)
            final_chunks.extend(merged)
        
        return final_chunks
    
    def _split_by_separator(self, text: str, separator: str) -> List[str]:
        """
        Split text by a separator.
        
        Args:
            text: Text to split
            separator: Separator to split on
            
        Returns:
            List of split text pieces
        """
        if separator:
            if self._keep_separator:
                # Keep the separator with the text
                splits = text.split(separator)
                return [
                    (separator + s if i > 0 else s)
                    for i, s in enumerate(splits)
                    if s
                ]
            else:
                return [s for s in text.split(separator) if s]
        else:
            return list(text)
    
    def _merge_splits(self, splits: List[str], separator: str) -> List[str]:
        """
        Merge splits into chunks of appropriate size.
        
        Args:
            splits: List of text splits to merge
            separator: Separator used for splitting
            
        Returns:
            List of merged chunks
        """
        separator_len = self._length_function(separator)
        
        docs = []
        current_doc = []
        total = 0
        
        for d in splits:
            _len = self._length_function(d)
            
            if total + _len + (separator_len if current_doc else 0) > self._chunk_size:
                if current_doc:
                    doc = self._join_docs(current_doc, separator)
                    if doc:
                        docs.append(doc)
                    
                    # Keep overlap
                    while total > self._chunk_overlap or (
                        total + _len + (separator_len if current_doc else 0) > self._chunk_size
                        and total > 0
                    ):
                        total -= self._length_function(current_doc[0]) + (
                            separator_len if len(current_doc) > 1 else 0
                        )
                        current_doc = current_doc[1:]
            
            current_doc.append(d)
            total += _len + (separator_len if len(current_doc) > 1 else 0)
        
        doc = self._join_docs(current_doc, separator)
        if doc:
            docs.append(doc)
        
        return docs
    
    def _join_docs(self, docs: List[str], separator: str) -> Optional[str]:
        """
        Join documents with separator.
        
        Args:
            docs: List of document strings
            separator: Separator to join with
            
        Returns:
            Joined string or None if empty
        """
        text = separator.join(docs).strip()
        return text if text else None
    
    def split_documents(self, documents: Iterable[Document]) -> List[Document]:
        """
        Split documents into chunks.
        
        Args:
            documents: Iterable of Document objects
            
        Returns:
            List of split Document objects
        """
        texts = []
        metadatas = []
        
        for doc in documents:
            texts.append(doc.page_content)
            metadatas.append(doc.metadata)
        
        return self.create_documents(texts, metadatas)
    
    def create_documents(
        self, 
        texts: List[str], 
        metadatas: Optional[List[dict]] = None
    ) -> List[Document]:
        """
        Create documents from texts.
        
        Args:
            texts: List of texts to split
            metadatas: Optional list of metadata dicts
            
        Returns:
            List of Document objects
        """
        _metadatas = metadatas or [{}] * len(texts)
        documents = []
        
        for i, text in enumerate(texts):
            chunks = self.split_text(text)
            for chunk in chunks:
                metadata = _metadatas[i].copy()
                doc = Document(page_content=chunk, metadata=metadata)
                documents.append(doc)
        
        return documents