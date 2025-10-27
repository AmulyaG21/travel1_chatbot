import logging
import time
import uuid
import os
from typing import Optional, List, Dict, Any, Union
import json
from pathlib import Path
from dataclasses import dataclass, asdict
import numpy as np
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams

from services.config import settings

logger = logging.getLogger("QdrantDB")
if not logger.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(h)
logger.setLevel(logging.INFO)

@dataclass
class Document:
    id: str
    text: str
    metadata: dict = None
    
    def to_dict(self):
        return {
            'id': self.id,
            'text': self.text,
            'metadata': self.metadata or {}
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'Document':
        return cls(
            id=data.get('id', str(uuid.uuid4())),
            text=data['text'],
            metadata=data.get('metadata', {})
        )

class QdrantDB:
    def __init__(self):
        """Initialize QdrantDB with Qdrant server connection."""
        self.collection_name = getattr(settings, "QDRANT_COLLECTION", "travel1_chatbot")
        model_name = getattr(settings, "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self.embedder = SentenceTransformer(model_name)
        
        # Initialize Qdrant client
        self.client = QdrantClient(
            url=getattr(settings, "QDRANT_URL", "http://localhost:6333"),
            api_key=getattr(settings, "QDRANT_API_KEY", None),
            timeout=30.0
        )
        
        # Ensure collection exists
        self._ensure_collection()
        
    def _ensure_collection(self) -> None:
        """Ensure the collection exists and has the correct configuration."""
        collections = self.client.get_collections().collections
        collection_names = [collection.name for collection in collections]
        
        if self.collection_name not in collection_names:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedder.get_sentence_embedding_dimension(),
                    distance=Distance.COSINE
                )
            )
            logger.info(f"Created new collection: {self.collection_name}")
        else:
            logger.info(f"Using existing collection: {self.collection_name}")
    
    def _load_data(self):
        """Load documents from JSON file if it exists."""
        if self.data_file.exists():
            try:
                with open(self.data_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.documents = {doc_id: Document.from_dict(doc) for doc_id, doc in data.items()}
                logger.info(f"Loaded {len(self.documents)} documents from {self.data_file}")
            except Exception as e:
                logger.error(f"Failed to load data: {e}")
                self.documents = {}
    
    def _save_data(self):
        """Save documents to JSON file."""
        try:
            with open(self.data_file, 'w', encoding='utf-8') as f:
                json.dump({doc_id: doc.to_dict() for doc_id, doc in self.documents.items()}, 
                         f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to save data: {e}")

    def ensure_collection(self, collection_name: Optional[str] = None):
        """Ensure collection exists (kept for backward compatibility)."""
        pass

    def create_collection(self, collection_name: str = None, recreate: bool = False) -> None:
        """Create a new collection with the specified name."""
        collection_name = collection_name or self.collection_name
        if recreate and self.data_file.exists():
            self.data_file.unlink()
            self.documents = {}
        logger.info(f"Collection '{collection_name}' is ready to use")

    def clear_collection(self, collection_name: str = None) -> None:
        """Clear all data from the specified collection in Qdrant.
        
        Args:
            collection_name: Name of the collection to clear. Uses default if not provided.
            
        Raises:
            RuntimeError: If the collection cannot be cleared.
        """
        collection_name = collection_name or self.collection_name
        
        try:
            logger.info(f"Clearing collection '{collection_name}' in Qdrant")
            
            # First try to delete all points in the collection
            self.client.delete(
                collection_name=collection_name,
                points_selector=models.Filter()
            )
            
            # Verify the collection is empty
            collection_info = self.client.get_collection(collection_name)
            if collection_info.points_count > 0:
                # If points still exist, recreate the collection
                logger.warning(f"Collection not empty after clear, recreating collection")
                self.client.recreate_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(
                        size=self.embedder.get_sentence_embedding_dimension(),
                        distance=Distance.COSINE
                    )
                )
                
            logger.info(f"Successfully cleared collection '{collection_name}'")
            
        except Exception as e:
            error_msg = f"Failed to clear collection '{collection_name}': {str(e)}"
            logger.error(error_msg, exc_info=True)
            raise RuntimeError(error_msg)

    def add_documents(self, documents: List[Dict[str, Any]], collection_name: str = None) -> None:
        """Add documents to the collection."""
        collection_name = collection_name or self.collection_name
        logger.info(f"Adding {len(documents)} documents to {collection_name}")
        
        for doc in documents:
            doc_id = doc.get("id", str(uuid.uuid4()))
            self.documents[doc_id] = Document(
                id=doc_id,
                text=doc["text"],
                metadata=doc.get("metadata", {})
            )
        
        self._save_data()
        logger.info(f"Successfully added {len(documents)} documents to {collection_name}")

    def search(
        self,
        query: str,
        collection_name: str = None,
        top_k: int = 5,
        score_threshold: float = 0.5
    ) -> List[Dict[str, Any]]:
        """Search for similar documents using on-the-fly embeddings."""
        collection_name = collection_name or self.collection_name
        logger.info(f"Searching in {collection_name} for: {query[:50]}...")

        if not self.documents:
            return []

        # Generate query embedding
        query_embedding = self.embedder.encode(query)
        
        # Calculate similarity for each document
        similarities = []
        for doc_id, doc in self.documents.items():
            # Generate document embedding on the fly
            doc_embedding = self.embedder.encode(doc.text)
            
            # Calculate cosine similarity
            similarity = np.dot(query_embedding, doc_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
            )
            
            if similarity >= score_threshold:
                similarities.append((similarity, doc))
        
        # Sort by similarity score (descending)
        similarities.sort(key=lambda x: x[0], reverse=True)
        
        # Get top-k results
        results = []
        for score, doc in similarities[:top_k]:
            results.append({
                "id": doc.id,
                "score": float(score),  # Convert numpy float to Python float for JSON serialization
                "text": doc.text,
                "metadata": doc.metadata or {}
            })
        
        logger.info(f"Found {len(results)} results")
        return results

    def get_collection_info(self, collection_name: str = None) -> Dict[str, Any]:
        """Get information about the collection."""
        collection_name = collection_name or self.collection_name
        try:
            collection = self.client.get_collection(collection_name)
            return {
                "name": collection.name,
                "documents_count": collection.points_count,
                "vectors_count": collection.vectors_count,
                "status": str(collection.status)
            }
        except Exception as e:
            logger.error(f"Error getting collection info for '{collection_name}': {str(e)}")
            return {
                "name": collection_name,
                "error": str(e)
            }

    def collection_exists(self, collection_name: str = None) -> bool:
        """Check if a collection exists in Qdrant."""
        collection_name = collection_name or self.collection_name
        try:
            collections = self.client.get_collections().collections
            return any(collection.name == collection_name for collection in collections)
        except Exception as e:
            logger.error(f"Error checking if collection exists: {str(e)}")
            return False
