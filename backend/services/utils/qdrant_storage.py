"""
Qdrant storage implementation for vector search and document storage.
"""
import logging
import uuid
from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel
from qdrant_client.grpc import Document
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
from qdrant_client.models import PointStruct, VectorParams, Distance, Filter
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer
from services.config import settings

# Configure logging
logger = logging.getLogger("QdrantStorage")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class QdrantDB:
    """Wrapper around Qdrant client with connection management."""
    def __init__(self):
        self.client = None
        self.embedder = None
        self._initialize()

    def _initialize(self):
        """Initialize Qdrant client and embedder."""
        try:
            from qdrant_client import QdrantClient
            self.client = QdrantClient(
                url=settings.QDRANT_URL,
                api_key=settings.QDRANT_API_KEY
            )
            self.embedder = SentenceTransformer(settings.EMBEDDING_MODEL)
            logger.info("✅ Qdrant client initialized successfully")
        except Exception as e:
            logger.error(f"❌ Failed to initialize Qdrant client: {e}")
            raise


class DocumentClassifier:
    """Class for classifying documents using a local LLM."""

    def __init__(self, model_name: str = "facebook/bart-large-mnli"):
        """Initialize the classifier with a local model.
        
        Args:
            model_name: Name of the HuggingFace model to use
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading classifier model: {model_name} on {self.device}")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            logger.info("Classifier model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading classifier model: {str(e)}")
            raise

    # def _get_categories(self) -> List[str]:
    #     """Define your custom categories here."""
    #     return [
    #         "Travel", "Technology", "Science", "Health", "Business",
    #         "Entertainment", "Sports", "Politics", "Education", "Food"
    #     ]

    def classify_document(self, text: str) -> Dict[str, Any]:
        """Classify a document and return metadata."""
        if not text.strip():
            return self._get_default_classification()
        
       
        try:
            if not text.strip():
                return self._get_default_classification()

            # Limit text length to avoid token limits
            truncated_text = text[:1000]  # Adjust based on model's max length

            # Get categories
            categories = self._get_categories()

            # Prepare the text for classification
            inputs = self.tokenizer(
                [truncated_text] * len(categories),
                categories,
                padding=True,
                truncation=True,
                return_tensors="pt"
            ).to(self.device)

            # Get model predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=1)
                scores = probs.diag().cpu().numpy()

            # Get top categories
            category_scores = list(zip(categories, scores))
            category_scores.sort(key=lambda x: x[1], reverse=True)

            # Prepare result
            top_category, top_score = category_scores[0]
            tags = [cat for cat, score in category_scores[:3] if score > 0.2]  # Threshold

            result = {
                "category": top_category,
                "category_confidence": float(top_score),
                "tags": tags,
                "summary": self._generate_summary(truncated_text),
                "classified": True
            }
            print("Classification result:", result)  # Add this line
            return result

        except Exception as e:
            print(f"Classification error: {str(e)}")
            return self._get_default_classification()

    def _generate_summary(self, text: str) -> str:
        """Generate a simple extractive summary (first 2 sentences)."""
        sentences = text.split('.')
        return '. '.join(sentences[:2]) + '.' if len(sentences) > 1 else text[:150] + '...'

    def _get_default_classification(self) -> Dict[str, Any]:
        """Return default classification for empty or error cases."""
        return {
            "category": "Uncategorized",
            "category_confidence": 0.0,
            "tags": [],
            "summary": "Unable to generate summary",
            "classified": False
        }


class QdrantStorage:
    """Handles document storage and retrieval using Qdrant vector database with chunking support."""

    def __init__(self, collection_name: str = None, enable_classification: bool = True, classification_model: str = "facebook/bart-large-mnli"):
        """Initialize the Qdrant storage.
        
        Args:
            collection_name: Name of the collection to use. 
            enable_classification: Whether to enable document classification.
            classification_model: Name of the HuggingFace model to use for classification.
        """
        self.db = QdrantDB()
        self.collection_name = collection_name or settings.QDRANT_COLLECTION
        self.classifier = DocumentClassifier(classification_model) if enable_classification else None
        self._ensure_collection()

    

    def _ensure_collection(self):
        """Ensure the collection exists with the correct configuration."""
        collections = self.db.client.get_collections()
        collection_names = [c.name for c in collections.collections]

        if self.collection_name not in collection_names:
            self.db.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.db.embedder.get_sentence_embedding_dimension(),
                    distance=Distance.COSINE
                )
            )
            logger.info(f"Created collection: {self.collection_name}")

    def _chunk_text(self, text: str, chunk_size: int = 200, overlap: int = 50) -> List[Dict[str, Any]]:
        """Split text into overlapping chunks with metadata.
        
        Args:
            text: The text to chunk
            chunk_size: Maximum size of each chunk in characters
            overlap: Number of characters to overlap between chunks
            
        Returns:
            List of chunks with text and metadata
        """
        if not text or not isinstance(text, str) or not text.strip():
            logger.warning("Empty or invalid text provided for chunking")
            return []

        # Clean the text - remove extra whitespace and normalize newlines
        text = ' '.join(line.strip() for line in text.splitlines() if line.strip())
        text_length = len(text)

        if text_length <= chunk_size:
            return [{
                'text': text,
                'metadata': {
                    'chunk-index': 0,
                    'start_pos': 0,
                    'end_pos': text_length,
                    'chunk_size': text_length
                }
            }]

        chunks = []
        start = 0

        while start < text_length - overlap:
            end = min(start + chunk_size, text_length)

            if end >= text_length:
                chunk_text = text[start:].strip()
                if chunk_text:
                    chunks.append({
                        'text': chunk_text,
                        'metadata': {
                            'chunk_index': len(chunks),
                            'start_pos': start,
                            'end_pos': text_length,
                            'chunk_size': len(chunk_text)
                        }
                    })
                break

            sentence_end = text.rfind('. ', start, end)
            if sentence_end > start + (chunk_size // 2):
                end = sentence_end + 1
            else:
                word_boundary = text.rfind(' ', start, end)
                if word_boundary > start + (chunk_size // 2):
                    end = word_boundary + 1

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    'text': chunk_text,
                    'metadata': {
                        'chunk_index': len(chunks),
                        'start_pos': start,
                        'end_pos': end,
                        'chunk_size': len(chunk_text)
                    }
                })

            next_start = max(start + 1, end - overlap)

            if next_start + chunk_size > text_length + overlap:
                remaining_text = text[next_start:].strip()
                if remaining_text:
                    chunks.append({
                        'text': remaining_text,
                        'metadata': {
                            'chunk_index': len(chunks),
                            'start_pos': next_start,
                            'end_pos': text_length,
                            'chunk_size': len(remaining_text)
                        }
                    })
                break
            start = next_start

        if chunks:
            avg_size = sum(len(chunk['text']) for chunk in chunks) / len(chunks)
            logger.info(f"Created {len(chunks)} chunks with average size {avg_size:.1f} characters")

            for i, chunk in enumerate(chunks[:3]):
                chunk_text = chunk['text']
                logger.debug(f"Chunk {i+1} (length: {len(chunk_text)}): {chunk_text[:50]}...")

        return chunks

    def add_documents(self, documents: List[Dict[str, Any]]) -> List[str]:
        """Add documents to the vector store with chunking and metadata support.
        
        Args:
            documents: List of documents, each containing:
                - text: The document content
                - metadata: Dict containing:
                    - source: Source identifier (e.g., file path)
                    - file_id: Unique identifier for the file (important for filtering)
                    - page: Page number (optional)
                    - Any additional metadata
                    
        Returns:
            List of document chunk IDs that were added
        """
        if not documents:
            return []

        points = []
        chunk_count = 0

        for doc in documents:
            if self.classifier:
                doc = self._enrich_document(doc)

            text = doc.get('text', '')
            metadata = doc.get('metadata', {})
            source = metadata.get('source', 'unknown')
            file_id = metadata.get('file_id')

            logger.debug(f"Processing document from source: {source}")
            logger.debug(f"Original text length: {len(text)} characters")

            text = ' '.join(line.strip() for line in text.splitlines() if line.strip())
            logger.debug(f"Text length after cleaning: {len(text)} characters")

            chunks = self._chunk_text(text)
            logger.info(f"Created {len(chunks)} chunks from document")

            for chunk_idx, chunk in enumerate(chunks):
                chunk_id = str(uuid.uuid4())

                chunk_metadata = {
                    'source': source,
                    'chunk_index': chunk_idx,
                    'total_chunks': len(chunks),
                    **metadata,
                    **chunk.get('metadata', {})
                }

                if file_id:
                    chunk_metadata['file_id'] = file_id

                try:
                    embedding = self.db.embedder.encode(chunk['text']).tolist()
                except Exception as e:
                    logger.error(f"Error generating embedding: {str(e)}")
                    continue

                point = PointStruct(
                    id=chunk_id,
                    vector=embedding,
                    payload={
                        'text': chunk['text'],
                        **chunk_metadata
                    }
                )

                points.append(point)
                logger.debug(f"Added chunk {chunk_idx + 1}/{len(chunks)} (ID: {chunk_id})")
                chunk_count += 1

        if points:
            logger.info(f"Adding {chunk_count} chunks to Qdrant")
            try:
                self.db.client.upsert(
                    collection_name=self.collection_name,
                    points=points,
                    wait=True
                )
                logger.info(f"Successfully added {chunk_count} chunks to Qdrant")
                return [str(p.id) for p in points]
            except Exception as e:
                logger.error(f"Error adding documents to Qdrant: {str(e)}")
                return []

        return self._upsert_points(points)

    def search(self, query: str, top_k: int = 5, filter_conditions: Optional[Dict] = None, file_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Search for similar document chunks."""
        try:
            query_embedding = self.db.embedder.encode(query).tolist()

            filters = []
            if filter_conditions:
                filters.append(self._build_filter_condition(filter_conditions))
            if file_id:
                filters.append(self._build_filter_condition({'file_id': file_id}))

            search_filters = models.Filter(
                must=filters if filters else None
            )

            search_results = self.db.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                query_filter=search_filters,
                limit=top_k
            )

            results = []
            for result in search_results:
                payload = result.payload or {}
                text = payload.get('text')
                metadata = payload.get('metadata', {})

                if isinstance(text, dict):
                    text = text.get('text', '')

                results.append({
                    'id': str(result.id),
                    'score': result.score,
                    'text': text or '',
                    'metadata': metadata
                })

            return results

        except Exception as e:
            logger.error(f"Error searching documents: {str(e)}")
            return []

    def _build_filter_condition(self, conditions: Dict) -> models.FieldCondition:
        """Build Qdrant filter condition from dictionary."""
        from qdrant_client import models as qdrant_models

        must_conditions = []

        for field, value in conditions.items():
            if value is not None:
                must_conditions.append(
                    qdrant_models.FieldCondition(
                        key=f"metadata.{field}",
                        match=qdrant_models.MatchValue(value=value)
                    )
                )

        return qdrant_models.Filter(must=must_conditions)

    def clear(self) -> bool:
        """Clear all documents from the collection."""
        try:
            self.db.client.delete_collection(collection_name=self.collection_name)
            self._ensure_collection()
            return True
        except Exception as e:
            logger.error(f"Error clearing collection: {str(e)}")
            return False

    def get_document_count(self) -> int:
        """Get the number of document chunks in the collection."""
        try:
            collection_info = self.db.client.get_collection(collection_name=self.collection_name)
            if hasattr(collection_info, 'vectors_count'):
                return collection_info.vectors_count
            elif hasattr(collection_info, 'points_count'):
                return collection_info.points_count
            elif hasattr(collection_info, 'result') and hasattr(collection_info.result, 'vectors_count'):
                return collection_info.result.vectors_count
            else:
                return self.db.client.count(
                    collection_name=self.collection_name
                ).count

        except Exception as e:
            logger.error(f"Error getting document count: {str(e)}")
            return 0

    def _enrich_document(self, document: Dict[str, Any]) -> Dict[str, Any]:
        """Enhance document with classification if enabled."""

        if not self.classifier:
            return document

        try:
            text = document.get('text', '')
            if not text:
                print("Warning: Document has no text content")
                return document

            print("\n=== Running Classification ===")
            print(f"Text length: {len(text)} characters")

            classification = self.classifier.classify_document(text)
            print(f"Classification result: {classification}")

            if 'metadata' not in document:
                document['metadata'] = {}

            document['metadata'].update(classification)
            print("Document after update:", document)
            return document

        except Exception as e:
            logger.error(f"Error enriching document: {str(e)}")
            print(f"Error during classification: {str(e)}")
            import traceback
            traceback.print_exc()
            return document

