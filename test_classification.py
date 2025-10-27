import sys
from pathlib import Path

# Add the project root to Python path
sys.path.append(str(Path(__file__).parent / "backend"))

# Now import from backend
from services.utils.qdrant_storage import QdrantStorage

def test_classification():
    # Initialize storage with classification enabled
    storage = QdrantStorage(collection_name="test_classification")
    
    # Test document
    test_doc = {
        'text': 'Paris is a beautiful city with amazing landmarks like the Eiffel Tower and Louvre Museum. The food and culture are wonderful too!',
        'metadata': {
            'source': 'test',
            'file_id': 'test_1'
        }
    }
    
    # Add document
    storage.add_documents([test_doc])
    
    # Search to retrieve the document with metadata
    results = storage.search("Paris travel", top_k=1)
    
    if results:
        print("\nClassification Results:")
        print("----------------------")
        print(f"Category: {results[0]['metadata'].get('category')}")
        print(f"Confidence: {results[0]['metadata'].get('category_confidence')}")
        print(f"Tags: {results[0]['metadata'].get('tags', [])}")
        print(f"Summary: {results[0]['metadata'].get('summary')}")
    else:
        print("No results found. Check if documents were added successfully.")

if __name__ == "__main__":
    test_classification()