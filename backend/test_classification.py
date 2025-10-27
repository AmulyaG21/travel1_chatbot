# test_classifier.py
import sys
from pathlib import Path

# Add the backend directory to Python path
sys.path.append(str(Path(__file__).parent))

# Now import the classifier
from services.utils.qdrant_storage import DocumentClassifier

def test_classifier():
    print("Initializing classifier...")
    # Initialize the classifier
    classifier = DocumentClassifier(model_name="facebook/bart-large-mnli")
    print("Classifier initialized successfully!")
    
    # Test text
    test_text = "Paris is a beautiful city with amazing landmarks like the Eiffel Tower"
    
    print("\nRunning classification...")
    # Get classification
    result = classifier.classify_document(test_text)
    
    # Print results
    print("\n=== Classification Results ===")
    print(f"Text: {test_text}")
    print(f"Category: {result.get('category')}")
    print(f"Confidence: {result.get('category_confidence')}")
    print(f"Tags: {result.get('tags', [])}")
    print(f"Summary: {result.get('summary')}")

if __name__ == "__main__":
    test_classifier()