import faiss
import numpy as np
import json
from sentence_transformers import SentenceTransformer

# =============================
# LOAD COMPONENTS
# =============================
INDEX_PATH = "embeddings_biomed/pdf_faiss.index"
TEXTS_PATH = "embeddings_biomed/pdf_texts.npy"
META_PATH = "embeddings_biomed/pdf_metadata.json"
MODEL_NAME = "pritamdeka/S-BioBert-snli-multinli-stsb"

print("🔍 Loading model and index...")
model = SentenceTransformer(MODEL_NAME)
index = faiss.read_index(INDEX_PATH)
texts = np.load(TEXTS_PATH, allow_pickle=True)
with open(META_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

print(f"✅ Loaded {len(texts)} chunks for semantic search.")

# =============================
# QUERY FUNCTION
# =============================
def search_query(query, top_k=5):
    # Encode query to same dimension & dtype
    query_vector = model.encode([query]).astype("float32")

    # Perform FAISS similarity search
    distances, indices = index.search(query_vector, top_k)

    print(f"\n🧠 Query: {query}\n")
    for i, idx in enumerate(indices[0]):
        meta = metadata[idx]
        print(f"Result {i+1}:")
        print(f"  📄 File: {meta.get('file_name', 'Unknown')}")
        print(f"  🧩 Chunk ID: {meta.get('chunk_id', 'N/A')}")
        print(f"  🧠 Preview: {texts[idx][:300]}...")
        print(f"  📏 Distance: {distances[0][i]:.4f}")
        print("-" * 80)

# =============================
# TEST IT
# =============================
if __name__ == "__main__":
    while True:
        q = input("\nEnter your query (or 'exit' to quit): ").strip()
        if q.lower() == "exit":
            break
        search_query(q)
