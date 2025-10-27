from fastapi import APIRouter, UploadFile, Form, Request, HTTPException, File
from services.file_processing.file_handler import FileHandler
from services.rag_pipeline import RAGPipeline
from core.database import QdrantDB  # Updated import
from fastapi.responses import StreamingResponse
from api.travel_api import TravelAPIClient
import os
import re
import logging

router = APIRouter()
file_handler = FileHandler()
rag_pipeline = RAGPipeline()
travel_client = TravelAPIClient()

# Initialize QdrantDB with logging
logger = logging.getLogger(__name__)
try:
    _db = QdrantDB()
    logger.info("Successfully initialized QdrantDB")
except Exception as e:
    logger.error(f"Failed to initialize QdrantDB: {e}")
    raise

@router.post("/flights/query")
def search_flights_query(query: str):
    """
    Example query: "flights from JFK to LHR from 2025-10-15 to 2025-10-22"
    """
    pattern = r"flights from (\w+) to (\w+) from (\d{4}-\d{2}-\d{2}) to (\d{4}-\d{2}-\d{2})"
    match = re.search(pattern, query, re.IGNORECASE)

    if not match:
        return {
            "error": "Query format not understood. Please use: 'flights from ORIGIN to DEST from YYYY-MM-DD to YYYY-MM-DD'"
        }

    origin, destination, outbound_date, return_date = match.groups()

    response = travel_client.search_flights(
        origin=origin,
        destination=destination,
        outbound_date=outbound_date,
        return_date=return_date
    )

    outbound_flights, return_flights = [], []

    for option in response.get("best_flights", []):
        for flight in option.get("flights", []):
            flight_info = {
                "airline": flight.get("airline"),
                "flight_number": flight.get("flight_number"),
                "departure": flight.get("departure_airport", {}).get("name"),
                "departure_time": flight.get("departure_airport", {}).get("time"),
                "arrival": flight.get("arrival_airport", {}).get("name"),
                "arrival_time": flight.get("arrival_airport", {}).get("time"),
                "duration_minutes": flight.get("duration"),
                "travel_class": flight.get("travel_class"),
            }

            if flight.get("departure_airport", {}).get("id") == origin:
                outbound_flights.append(flight_info)
            else:
                return_flights.append(flight_info)

    return {
        "origin": origin,
        "destination": destination,
        "outbound_date": outbound_date,
        "return_date": return_date,
        "results": {
            "outbound": outbound_flights,
            "return": return_flights
        }
    }

@router.post("/upload-file")
async def upload_file(file: UploadFile = File(...)):
    try:
        # Save the uploaded file temporarily
        file_path = f"temp_{file.filename}"
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Process the file
        file_handler = FileHandler()
        result = file_handler.process_and_store(file_path)  # Removed 'await' here
        
        # Clean up the temporary file
        import os
        if os.path.exists(file_path):
            os.remove(file_path)
        
        # Return the result from process_and_store
        return result
        
    except Exception as e:
        # Log the error for debugging
        logger.error(f"Error processing file upload: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error processing file: {str(e)}"
        )
@router.post("/query")
async def query_text(
    request: Request,
    query: str = Form(None),
    stream: bool = Form(False),
):
    """Handle file-based queries only"""
    try:
        # If no form data, try to get JSON
        if query is None:
            try:
                data = await request.json()
                query = data.get('query', '')
                stream = data.get('stream', False)
            except:
                raise HTTPException(status_code=400, detail="Invalid request format. Send as form or JSON with 'query' field")

        if not query:
            raise HTTPException(status_code=400, detail="Query is required")

        # Directly handle the query with RAG pipeline
        if stream:
            generator = rag_pipeline.stream_answer(query=query, conversation_id=None)
            return StreamingResponse(generator, media_type="text/plain")
        else:
            result = rag_pipeline.answer_query(query=query, conversation_id=None)
            if isinstance(result, dict):
                return {
                    "response": result.get("response", "No response generated"),
                    "citations": result.get("citations", [])
                }
            return {"response": result}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        
@router.post("/clear-db")
async def clear_db():
    """
    Clear all documents from the database collection.
    
    This endpoint will:
    1. Attempt to clear the collection using the QdrantStorage interface
    2. Verify the collection is empty after clearing
    """
    try:
        # Get current collection info before deletion
        collection_info = _db.get_collection_info()
        collection_name = collection_info.get('name', 'default_collection')
        previous_count = collection_info.get('documents_count', 0)
        
        logger.info(f"Starting to clear collection '{collection_name}' with {previous_count} documents")
        
        # Clear the collection using QdrantStorage
        from services.utils.qdrant_storage import QdrantStorage
        storage = QdrantStorage()
        
        if storage.clear():
            # Verify the collection is empty
            new_count = storage.get_document_count() or 0
            if new_count == 0:
                return {
                    "status": "success",
                    "message": f"Successfully cleared collection '{collection_name}'. Removed {previous_count} documents.",
                    "documents_removed": previous_count
                }
            else:
                return {
                    "status": "partial_success",
                    "message": f"Cleared collection but verification failed. Expected 0 documents, found {new_count}.",
                    "documents_removed": max(0, previous_count - new_count)
                }
        else:
            return {
                "status": "error",
                "message": "Failed to clear the collection.",
                "documents_removed": 0
            }
            
    except Exception as e:
        logger.error(f"Error clearing database: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to clear database: {str(e)}"
        )