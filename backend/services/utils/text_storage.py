"""
Handles storing and retrieving documents using QdrantDB.
"""

import logging
import time
import uuid
from typing import List, Dict, Any, Optional, Union

from qdrant_client.http.models import Filter, PointStruct, UpdateStatus
from qdrant_client.http.exceptions import UnexpectedResponse

from core.database import QdrantDB

logger = logging.getLogger(__name__)

class TextStorage:
    """
    A class to handle storage and retrieval of text documents using QdrantDB.
    Provides methods for adding, searching, and managing document collections.
    """
    
    def __init__(self, collection_name: str = None):
        """
        Initialize the TextStorage with a QdrantDB instance.
        
        Args:
            collection_name: Name of the collection to use. If None, uses default from settings.
        """
        self.db = QdrantDB()
        self.collection_name = collection_name or getattr(self.db, 'collection_name', 'default_collection')
        
        # Ensure the collection exists
        self.db.ensure_collection(self.collection_name)
    
    def add_documents(self, documents: List[Dict[str, Any]], batch_size: int = 20) -> List[str]:
        """
        Add multiple documents to the storage with batching and retries.
        
        Args:
            documents: List of document dictionaries with 'text' and optional 'metadata' fields
            batch_size: Number of documents to process in each batch
            
        Returns:
            List of document IDs that were added
        """
        if not documents:
            return []
            
        all_ids = []
        
        # Process documents in batches
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            batch_ids = self._process_batch(batch)
            all_ids.extend(batch_ids)
            
        return all_ids
    
    def _process_batch(self, batch: List[Dict[str, Any]], max_retries: int = 3) -> List[str]:
        """Process a batch of documents with retry logic."""
        points = []
        for doc in batch:
            doc_id = doc.get('id', str(uuid.uuid4()))
            text = doc.get('text', '')
            metadata = doc.get('metadata', {})
            
            # Skip empty documents
            if not text:
                continue
                
            try:
                # Encode the text to get vector representation
                vector = self.db.embedder.encode(text, show_progress_bar=False).tolist()
                
                point = PointStruct(
                    id=doc_id,
                    vector=vector,
                    payload={
                        'text': text,
                        'metadata': metadata
                    }
                )
                points.append(point)
            except Exception as e:
                logger.error(f"Error encoding document {doc_id}: {str(e)}")
                continue
        
        if not points:
            return []
            
        # Retry logic for upsert
        last_exception = None
        for attempt in range(max_retries):
            try:
                # Add to Qdrant
                self.db.client.upsert(
                    collection_name=self.collection_name,
                    points=points,
                    wait=True
                )
                return [str(p.id) for p in points]
                
            except Exception as e:
                last_exception = e
                wait_time = (attempt + 1) * 2  # Exponential backoff
                logger.warning(
                    f"Attempt {attempt + 1} failed for batch upsert. "
                    f"Retrying in {wait_time} seconds. Error: {str(e)}"
                )
                time.sleep(wait_time)
        
        # If we get here, all retries failed
        error_msg = f"Failed to upsert batch after {max_retries} attempts: {str(last_exception)}"
        logger.error(error_msg)
        raise RuntimeError(error_msg)
    
    def search(self, query: str, top_k: int = 5, **filters) -> List[Dict[str, Any]]:
        """
        Search for similar documents to the query.
        
        Args:
            query: The search query string
            top_k: Number of results to return
            **filters: Additional filters for the search
            
        Returns:
            List of matching documents with scores
        """
        try:
            # Encode the query
            query_embedding = self.db.embedder.encode(query, show_progress_bar=False).tolist()
            
            # Search in Qdrant
            search_result = self.db.client.search(
                collection_name=self.collection_name,
                query_vector=queryembedding,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
                **filters
            )
            
            # Format results
            results = []
            for hit in search_result:
                payload = hit.payload or {}
                results.append({
                    'id': hit.id,
                    'text': payload.get('text', ''),
                    'metadata': payload.get('metadata', {}),
                    'score': hit.score
                })
                
            return results
            
        except Exception as e:
            logger.error(f"Error searching documents: {str(e)}")
            return []
    
    def clear_collection(self) -> bool:
        """
        Clear all documents from the collection.
        
        Returns:
            bool: True if the collection was cleared successfully, False otherwise
        """
        try:
            self.db.client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(must=[])
            )
            return True
        except Exception as e:
            logger.error(f"Error clearing collection: {str(e)}")
            return False
    
    def get_document_count(self) -> int:
        """
        Get the number of documents in the collection.
        
        Returns:
            int: Number of documents in the collection
        """
        try:
            collection_info = self.db.client.get_collection(self.collection_name)
            return collection_info.points_count
        except Exception as e:
            logger.error(f"Error getting document count: {str(e)}")
            return 0
    
    def get_collection_info(self) -> Dict[str, Any]:
        """
        Get information about the collection.
        
        Returns:
            Dict containing collection information
        """
        try:
            collection_info = self.db.client.get_collection(self.collection_name)
            return {
                'name': collection_info.name,
                'documents_count': collection_info.points_count,
                'vector_size': collection_info.config.params.vectors.size,
                'distance': collection_info.config.params.vectors.distance.name
            }
        except Exception as e:
            logger.error(f"Error getting collection info: {str(e)}")
            return {
                'name': self.collection_name,
                'error': str(e)
            }
