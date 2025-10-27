#!/usr/bin/env python3

# Comprehensive pipeline test
from services.file_processing.file_handler import FileHandler
from services.file_processing.text_extractor import extract_segments
from services.file_processing.chunker import Chunker
from services.utils.qdrant_storage import QdrantStorage
import os

def test_pipeline():
    print("=== Testing Complete Pipeline ===")

    file_path = 'temp/Off-Season_Destinations.pdf'
    print(f'Processing file: {file_path}')

    # Step 1: Extract segments
    segments = extract_segments(file_path)
    print(f'1. Extracted {len(segments)} segments')

    # Step 2: Chunk segments
    chunker = Chunker()
    sub_chunks = chunker.chunk_segments(segments)
    print(f'2. Created {len(sub_chunks)} sub-chunks')

    # Step 3: Check first chunk
    if sub_chunks:
        first_chunk = sub_chunks[0]
        text_chunk = first_chunk.get('text_chunk', '')
        print(f'3. First chunk text length: {len(text_chunk)}')
        print(f'   First chunk preview: {repr(text_chunk[:50])}')

    # Step 4: Test storage
    storage = QdrantStorage()
    if sub_chunks:
        # Create document like file_handler does
        vec = [0.1] * 384  # dummy embedding for testing
        meta = first_chunk
        documents = [{
            'text': meta.get('text_chunk', ''),
            'id': 'test-chunk-1',
            'metadata': {
                'source': meta.get('source'),
                'page': meta.get('page'),
                'embedding': vec
            }
        }]

        print(f'4. Created document with text length: {len(documents[0]["text"])}')

        try:
            storage.add_documents(documents)
            print('5. Storage successful')

            # Test search
            search_results = storage.search('seasonal', top_k=1)
            print(f'6. Search found {len(search_results)} results')

            if search_results:
                result = search_results[0]
                text_content = result.get('text', '')
                print(f'   Search result text length: {len(text_content)}')
                print(f'   Search result preview: {repr(text_content[:50])}')

        except Exception as e:
            print(f'   Storage/search error: {e}')
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    test_pipeline()
