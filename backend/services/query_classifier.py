from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field
from .gemini_api import GeminiAPI  # Assuming you have a Gemini API client

class QueryCategory(str, Enum):
    """Categories for classifying user queries."""
    FLIGHT = "flight"
    HOTEL = "hotel"
    ACTIVITY = "activity"
    TRANSPORTATION = "transportation"
    GENERAL = "general"
    UNKNOWN = "unknown"

class QueryClassification(BaseModel):
    """Structured classification of a user query."""
    category: QueryCategory = Field(..., description="The primary category of the query")
    subcategory: Optional[str] = Field(None, description="More specific subcategory if applicable")
    is_booking: bool = Field(False, description="Whether the query is a booking request")
    requires_followup: bool = Field(False, description="Whether the query requires follow-up questions")
    entities: Dict[str, str] = Field(default_factory=dict, description="Extracted entities from the query")

class QueryClassifier:
    """Classifies user queries using LLM."""
    
    def __init__(self, gemini_api: GeminiAPI):
        self.gemini = gemini_api
        self.system_prompt = """
        You are an expert travel assistant that classifies user queries into categories.
        Your task is to analyze the user's query and determine the most appropriate category.
        
        Categories:
        - flight: Anything related to flights, airlines, tickets, etc.
        - hotel: Hotel bookings, accommodations, room types, etc.
        - activity: Tours, attractions, things to do, etc.
        - transportation: Local transport, car rentals, taxis, etc.
        - general: General travel questions, recommendations, etc.
        - unknown: If the query doesn't fit any category.
        
        For each query, provide:
        1. The main category
        2. A subcategory if applicable
        3. Whether it's a booking request
        4. If it requires follow-up questions
        5. Any relevant entities (dates, locations, numbers, etc.)
        
        Respond in JSON format with the following structure:
        {
            "category": "category_name",
            "subcategory": "subcategory_name",
            "is_booking": boolean,
            "requires_followup": boolean,
            "entities": {
                "entity_type": "value"
            }
        }
        """
    
    async def classify(self, query: str) -> QueryClassification:
        """Classify a user query."""
        prompt = f"""
        Analyze the following travel-related query and classify it:
        
        Query: "{query}"
        
        Respond with the classification in the specified JSON format.
        """
        
        try:
            # Get the raw response from the LLM
            response = await self.gemini.generate_text(
                prompt=prompt,
                system_prompt=self.system_prompt,
                max_tokens=500,
                temperature=0.3
            )
            
            # Parse the response into our structured format
            classification_data = self._parse_response(response)
            return QueryClassification(**classification_data)
            
        except Exception as e:
            # Fallback to general category in case of errors
            return QueryClassification(
                category=QueryCategory.GENERAL,
                is_booking=False,
                requires_followup=True
            )
    
    def _parse_response(self, response: str) -> dict:
        """Parse the LLM response into a structured format."""
        # This is a simplified version - you might need to implement
        # more robust parsing based on your LLM's response format
        import json
        try:
            # Try to parse the response as JSON
            data = json.loads(response)
            
            # Validate and transform the data
            return {
                "category": data.get("category", "general").lower(),
                "subcategory": data.get("subcategory"),
                "is_booking": bool(data.get("is_booking", False)),
                "requires_followup": bool(data.get("requires_followup", False)),
                "entities": dict(data.get("entities", {}))
            }
        except json.JSONDecodeError:
            # Fallback if JSON parsing fails
            return {
                "category": "general",
                "is_booking": False,
                "requires_followup": True,
                "entities": {}
            }
