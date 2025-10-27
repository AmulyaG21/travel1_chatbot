#!/usr/bin/env python3

# Test script for the clear_collection functionality
import sys
import os

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from core.database import QdrantDB

    def test_clear_collection():
        print("=== Testing clear_collection method ===")

        # Initialize database
        db = QdrantDB()
        print(f"Connected to collection: {db.collection_name}")

        # Check initial collection info
        try:
            initial_info = db.get_collection_info()
            print(f"Initial collection info: {initial_info}")
        except Exception as e:
            print(f"Could not get initial collection info: {e}")

        # Test clear collection
        print("Testing clear_collection...")
        db.clear_collection()
        print("✓ Collection cleared successfully!")

        # Check collection info after clearing
        try:
            after_info = db.get_collection_info()
            print(f"After clearing collection info: {after_info}")
        except Exception as e:
            print(f"Could not get collection info after clearing: {e}")

        print("✓ Test completed successfully!")

    if __name__ == "__main__":
        test_clear_collection()

except Exception as e:
    print(f"Error during testing: {e}")
    import traceback
    traceback.print_exc()
