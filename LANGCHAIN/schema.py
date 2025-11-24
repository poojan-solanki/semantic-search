from dataclasses import dataclass, field
from typing import Dict, Any

@dataclass
class Document:
    """
    Mimics langchain.schema.document.Document.
    Stores text content and associated metadata.
    """
    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
