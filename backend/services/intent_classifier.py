from typing import Dict, List, Optional, Tuple
import logging
from enum import Enum
from services.gemini_api import GeminiClient

logger = logging.getLogger("IntentClassifier")

class IntentType(str, Enum):
    FLIGHT_SEARCH = "flight_search"
    HOTEL_BOOKING = "hotel_booking"
    TRAVEL_INFO = "travel_information"
    DOCUMENT_QUERY = "document_query"
    CHITCHAT = "chitchat"
    UNKNOWN = "unknown"

class IntentClassifier:
    def __init__(self, gemini_client: Optional[GeminiClient] = None):
        self.gemini_client = gemini_client or GeminiClient()
        self._setup_prompts()

    def _setup_prompts(self):
        """Initialize the prompt templates for intent classification."""
        self.system_prompt = """You are an expert travel assistant. Your task is to classify the user's query into one of the following intents:
        
        - flight_search: Queries about finding or booking flights, checking flight status, etc.
        - hotel_booking: Queries about finding or booking hotels, checking availability, etc.
        - travel_information: General travel-related questions, visa info, travel advisories, etc.
        - document_query: Questions that should be answered using the uploaded documents.
        - chitchat: Casual conversation, greetings, thanks, etc.
        - unknown: If the query doesn't fit any other category.
        
        Respond ONLY with the intent name in lowercase, nothing else.
        """
        
        self.examples = [
            ("find me a flight from new york to london", "flight_search"),
            ("book a hotel in paris for next week", "hotel_booking"),
            ("what's the best time to visit japan?", "travel_information"),
            ("hi, how are you?", "chitchat"),
            ("what's the weather like?", "unknown"),
            ("what does my travel insurance cover?", "document_query")
        ]

    async def classify_intent(self, query: str) -> Tuple[IntentType, float]:
        """
        Classify the user's query into an intent.
        
        Args:
            query: The user's input text
            
        Returns:
            A tuple of (intent_type, confidence_score)
        """
        if not query or not query.strip():
            return IntentType.UNKNOWN, 0.0
            
        # Simple keyword-based classification first (faster and more reliable for clear cases)
        keyword_intent = self._classify_with_keywords(query)
        if keyword_intent != IntentType.UNKNOWN:
            return keyword_intent, 0.95  # High confidence for keyword matches
            
        # For ambiguous cases, use the LLM
        try:
            # Prepare few-shot examples
            examples_text = "\n".join([f"User: {q}\nIntent: {i}" for q, i in self.examples])
            
            prompt = f"""{self.system_prompt}
            
            Here are some examples:
            {examples_text}
            
            Now classify this query:
            User: {query}
            Intent:"""
            
            # Get the raw response from the LLM
            response = await self.gemini_client.generate_text(prompt, max_tokens=20)
            
            # Clean and validate the response
            intent_str = response.strip().lower()
            try:
                return IntentType(intent_str), 0.9  # Slightly lower confidence for LLM classification
            except ValueError:
                logger.warning(f"Received invalid intent: {intent_str}")
                return IntentType.UNKNOWN, 0.5
                
        except Exception as e:
            logger.error(f"Error in intent classification: {e}")
            return IntentType.UNKNOWN, 0.3  # Low confidence on error
    
    def _classify_with_keywords(self, query: str) -> IntentType:
        """Simple keyword-based intent classification."""
        query = query.lower()
        
        flight_terms = ["flight", "fly", "airline", "airport", "book a flight"]
        hotel_terms = ["hotel", "book a room", "accommodation", "stay", "hostel"]
        travel_terms = ["visa", "passport", "travel advisory", "best time to visit", "weather in"]
        
        if any(term in query for term in flight_terms):
            return IntentType.FLIGHT_SEARCH
        if any(term in query for term in hotel_terms):
            return IntentType.HOTEL_BOOKING
        if any(term in query for term in travel_terms):
            return IntentType.TRAVEL_INFO
            
        return IntentType.UNKNOWN
