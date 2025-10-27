#!/usr/bin/env python3

# Test QdrantDB directly
from core.database import QdrantDB

def test_qdrant_db():
    print("=== Testing QdrantDB directly ===")

    db = QdrantDB()

    # Create a test document
    test_doc = {
        'text': 'This is a test document for debugging purposes',
        'id': 'test-debug-1',
        'metadata': {
            'source': 'test.pdf',
            'page': 1,
            'embedding': [0.1] * 384  # Dummy embedding
        }
    }

    print('Testing QdrantDB.add_documents with test document')
    print(f'Text length: {len(test_doc["text"])}')
    print(f'Text preview: {repr(test_doc["text"][:50])}')

    try:
        result = db.add_documents([test_doc])
        print(f'Add result: {result}')

        # Test search
        search_results = db.search('test document', top_k=1)
        print(f'Search found {len(search_results)} results')

        if search_results:
            result = search_results[0]
            print(f'Search result text length: {len(result.get("text", ""))}')
            print(f'Search result text preview: {repr(result.get("text", "")[:50])}')

    except Exception as e:
        print(f'Error: {e}')
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_qdrant_db()
