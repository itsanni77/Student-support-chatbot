from ingest import get_collection

collection = get_collection()
all_data = collection.get()

if all_data["ids"]:
    collection.delete(ids=all_data["ids"])
    print(f"Deleted {len(all_data['ids'])} chunks. Knowledge base is now empty.")
else:
    print("Knowledge base was already empty.")