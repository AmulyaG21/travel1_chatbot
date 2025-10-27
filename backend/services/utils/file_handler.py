import os
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import asyncio

from services.utils.text_storage import TextStorage
from .document_loader import DocumentLoader
from services.file_processing.chunking_strategy import ChunkingStrategy

logger = logging.getLogger(__name__)

class FileHandler:
    def __init__(self, storage: Optional[TextStorage] = None):
        self.storage = storage or TextStorage()
        self.document_loader = DocumentLoader()
        self.chunking_strategy = ChunkingStrategy()

    async def process_and_store(self, file_path: str, **kwargs) -> Dict[str, Any]:
        """
        Process a file and store its contents in the vector store.
        
        Args:
            file_path: Path to the file to process
            **kwargs: Additional arguments for processing
            
        Returns:
            Dict with processing results
        """
        try:
            # Load document
            document = await self.document_loader.load_document(file_path)
            if not document:
                raise ValueError("Failed to load document")
            
            # Chunk document
            chunks = self.chunking_strategy.chunk_document(document, **kwargs)
            if not chunks:
                raise ValueError("No content found in document")
            
            # Store chunks
            document_ids = await self.storage.add_documents(chunks)
            
            return {
                "status": "success",
                "document_id": str(id(document)),
                "chunks_processed": len(document_ids),
                "file_path": file_path
            }
            
        except Exception as e:
            logger.error(f"Error processing file {file_path}: {str(e)}", exc_info=True)
            return {
                "status": "error",
                "error": str(e),
                "file_path": file_path
            }
    
    def get_file_info(self, file_path: str) -> Dict[str, Any]:
        """
        Get information about a file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Dict with file information
        """
        try:
            path = Path(file_path)
            return {
                "exists": path.exists(),
                "size": path.stat().st_size if path.exists() else 0,
                "extension": path.suffix.lower(),
                "name": path.name
            }
        except Exception as e:
            logger.error(f"Error getting file info for {file_path}: {str(e)}")
            return {
                "exists": False,
                "error": str(e)
            }

    async def chunk_and_embed(self, file_path: str, **kwargs) -> Dict[str, Any]:
        """
        Process a file by chunking and embedding its contents.
        
        Args:
            file_path: Path to the file
            **kwargs: Additional arguments for processing
            
        Returns:
            Dict with processing results
        """
        try:
            # Load and process the document
            document = await self.document_loader.load_document(file_path)
            if not document:
                raise ValueError("Failed to load document")
            
            # Chunk the document
            chunks = self.chunking_strategy.chunk_document(document, **kwargs)
            if not chunks:
                raise ValueError("No content found in document")
            
            # Store the chunks
            if self.storage:
                document_ids = await self.storage.add_documents(chunks)
                return {
                    "status": "success",
                    "chunks_processed": len(document_ids),
                    "file_path": file_path
                }
            else:
                return {
                    "status": "error",
                    "error": "No storage configured",
                    "file_path": file_path
                }
                
        except Exception as e:
            logger.error(f"Error in chunk_and_embed for {file_path}: {str(e)}", exc_info=True)
            return {
                "status": "error",
                "error": str(e),
                "file_path": file_path
            }