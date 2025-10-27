#!/usr/bin/env python3

# Test QdrantStorage directly
from services.utils.qdrant_storage import QdrantStorage

def test_qdrant_storage():
    print("=== Testing QdrantStorage directly ===")

    storage = QdrantStorage()

    # Create a test document
    test_doc = {
        'text': 'This is a test document for QdrantStorage',
        'id': 'test-storage-1',
        'metadata': {
            'source': 'test.pdf',
            'page': 1,
            'embedding': [0.1] * 384
        }
    }

    print('Testing QdrantStorage.add_documents')
    print(f'Collection name: {storage.collection_name}')

    try:
        storage.add_documents([test_doc])
        print('Add successful')

        # Test search
        search_results = storage.search('test document', top_k=1)
        print(f'Search found {len(search_results)} results')

        if search_results:
            result = search_results[0]
            text_content = result.get('text', '')
            print(f'Search result text length: {len(text_content)}')
            print(f'Search result text preview: {repr(text_content[:50])}')

    except Exception as e:
        print(f'Error: {e}')
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_qdrant_storage()
