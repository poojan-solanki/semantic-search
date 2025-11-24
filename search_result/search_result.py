from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class SearchResult:
    """Data class for search results"""
    content: str
    file_name: str
    file_path: str
    page_number: int
    similarity_score: float
    chunk_id: str
    metadata: Dict[str, Any] = None