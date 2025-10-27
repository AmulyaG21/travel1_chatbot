"""
File handling utilities for processing and storing uploaded files.
"""
import os
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

from services.utils.text_storage import TextStorage

logger = logging.getLogger(__name__)

class FileHandler:
    """
    Handles file uploads, processing, and storage in the vector database.
    """
    
    def __init__(self):
        """Initialize the FileHandler with required components."""
        self.storage = TextStorage()
        self.supported_extensions = {
            '.pdf', '.txt', '.md', '.csv', '.docx', '.pptx', '.xlsx'
        }
    
    def process_and_store(self, file_path: str) -> Dict[str, Any]:
        """
        Process an uploaded file and store its contents in the vector database.
        
        Args:
            file_path: Path to the uploaded file
            
        Returns:
            Dict containing processing results
        """
        try:
            # Validate file extension
            file_ext = Path(file_path).suffix.lower()
            if file_ext not in self.supported_extensions:
                raise ValueError(f"Unsupported file type: {file_ext}")
            
            # Process the file using TextStorage
            logger.info(f"Processing file: {file_path}")
            
            # Read the file content
            with open(file_path, 'rb') as f:
                file_content = f.read()
            
            # Prepare document for storage
            document = {
                'text': file_content.decode('utf-8', errors='ignore'),
                'metadata': {
                    'source': Path(file_path).name,
                    'type': 'file_upload',
                    'file_extension': file_ext
                }
            }
            
            # Store the document in the vector database (synchronous call)
            doc_ids = self.storage.add_documents([document])
            
            if not doc_ids:
                raise ValueError("Failed to store document in the database")
            
            return {
                'status': 'success',
                'message': 'File processed and stored successfully',
                'document_id': doc_ids[0] if doc_ids else None,
                'file_name': Path(file_path).name
            }
            
        except Exception as e:
            logger.error(f"Error processing file {file_path}: {str(e)}", exc_info=True)
            raise

    def get_supported_formats(self) -> List[str]:
        """
        Get a list of supported file formats.
        
        Returns:
            List of supported file extensions (with leading dot)
        """
        return list(self.supported_extensions)
    
    def validate_file(self, file_path: str) -> Dict[str, Any]:
        """
        Validate if a file can be processed.
        
        Args:
            file_path: Path to the file to validate
            
        Returns:
            Dict with validation results
        """
        try:
            if not os.path.exists(file_path):
                return {"valid": False, "error": "File does not exist"}
                
            file_ext = Path(file_path).suffix.lower()
            if file_ext not in self.supported_extensions:
                return {
                    "valid": False,
                    "error": f"Unsupported file type. Supported types: {', '.join(self.supported_extensions)}"
                }
                
            file_size = os.path.getsize(file_path)
            max_size_mb = 50  # 50MB max file size
            if file_size > max_size_mb * 1024 * 1024:
                return {
                    "valid": False,
                    "error": f"File too large. Maximum size is {max_size_mb}MB"
                }
                
            return {"valid": True, "file_size": file_size, "file_extension": file_ext}
            
        except Exception as e:
            return {"valid": False, "error": f"Validation error: {str(e)}"}