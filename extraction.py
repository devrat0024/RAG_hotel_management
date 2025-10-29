import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from tqdm import tqdm

# =============================
# CONFIG
# =============================
DATA_FOLDER = "json"         
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
OUTPUT_DIR = "embeddings"

# =============================
# STEP 1 — LOAD TEXTS + BASIC METADATA
# =============================
def load_texts_with_metadata(folder):
    documents = []
    metadata = []

    for file_name in os.listdir(folder):
        if not file_name.endswith(".json"):
            continue

        path = os.path.join(folder, file_name)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Try to extract by structure
        if "pages" in data:
            for page in data["pages"]:
                text = page.get("content", "")
                page_number = page.get("page_number", None)
                sentences = text.split(". ")
                for sentence in sentences:
                    sentence = sentence.strip()
                    if len(sentence) > 10:
                        documents.append(sentence)
                        metadata.append({
                            "file_name": file_name,
                            "page_number": page_number
                        })

        elif "sentences" in data:
            for s in data["sentences"]:
                if len(s.strip()) > 10:
                    documents.append(s.strip())
                    metadata.append({
                        "file_name": file_name,
                        "page_number": None
                    })

        elif "extracted_text" in data:
            sentences = data["extracted_text"].split(". ")
            for s in sentences:
                if len(s.strip()) > 10:
                    documents.append(s.strip())
                    metadata.append({
                        "file_name": file_name,
                        "page_number": None
                    })

    print(f"✅ Loaded {len(documents)} text entries with metadata.")
    return documents, metadata


# =============================
# STEP 2 — CHUNKING / PARTITIONING
# =============================
def chunk_texts_with_meta(texts, metadata, chunk_size=400, overlap=50):
    chunks, chunk_meta = [], []
    current_chunk, current_meta = [], []
    current_len = 0
    chunk_id = 0

    for text, meta in zip(texts, metadata):
        words = text.split()
        if current_len + len(words) > chunk_size:
            chunks.append(" ".join(current_chunk))
            chunk_meta.append({
                "file_name": meta["file_name"],
                "page_number": meta.get("page_number"),
                "chunk_id": chunk_id
            })
            chunk_id += 1
            current_chunk = current_chunk[-overlap:]
            current_len = len(current_chunk)
        current_chunk.extend(words)
        current_len += len(words)

    if current_chunk:
        chunks.append(" ".join(current_chunk))
        chunk_meta.append({
            "file_name": meta["file_name"],
            "page_number": meta.get("page_number"),
            "chunk_id": chunk_id
        })

    print(f"✅ Created {len(chunks)} chunks with metadata.")
    return chunks, chunk_meta


# =============================
# STEP 3 — CREATE EMBEDDINGS
# =============================
def create_embeddings(chunks, model_name=EMBEDDING_MODEL):
    print(f"🔍 Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)
    embeddings = model.encode(chunks, convert_to_numpy=True, show_progress_bar=True)
    return embeddings


# =============================
# STEP 4 — BUILD FAISS INDEX
# =============================
def build_faiss_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    print(f"✅ FAISS index built with {embeddings.shape[0]} vectors.")
    return index


# =============================
# STEP 5 — SAVE EVERYTHING
# =============================
def save_outputs(index, chunks, metadata):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    faiss.write_index(index, os.path.join(OUTPUT_DIR, "pdf_faiss.index"))
    np.save(os.path.join(OUTPUT_DIR, "pdf_texts.npy"), np.array(chunks, dtype=object))

    with open(os.path.join(OUTPUT_DIR, "pdf_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print(f"💾 Saved FAISS index and metadata to '{OUTPUT_DIR}'")


# =============================
# MAIN PIPELINE
# =============================
if __name__ == "__main__":
    texts, base_meta = load_texts_with_metadata(DATA_FOLDER)
    chunks, chunk_meta = chunk_texts_with_meta(texts, base_meta, chunk_size=400, overlap=50)
    embeddings = create_embeddings(chunks)
    index = build_faiss_index(embeddings)
    save_outputs(index, chunks, chunk_meta)
