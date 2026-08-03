from ingest import get_collection

collection = get_collection()
all_data = collection.get()

print(f"Total chunks: {len(all_data['documents'])}\n")

for i, (doc, meta) in enumerate(zip(all_data["documents"], all_data["metadatas"])):
    print(f"--- Chunk {i} (source: {meta.get('source', 'unknown')}) ---")
    print(doc[:150])
    print()