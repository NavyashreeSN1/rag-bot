import os, pickle, faiss
import numpy as np
from sentence_transformers import SentenceTransformer

def build_faiss_index(docs, model_name, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    embedder = SentenceTransformer(model_name)

    all_embeddings = []
    metadata = []

    for filename, chunks in docs.items():
        for chunk in chunks:
            embedding = embedder.encode(chunk)
            all_embeddings.append(embedding)
            metadata.append(chunk)

    embeddings = np.array(all_embeddings).astype("float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, os.path.join(save_dir, "docs.index"))
    with open(os.path.join(save_dir, "metadata.pkl"), "wb") as f:
        pickle.dump(metadata, f)

    print(f"✅ Saved FAISS index and metadata in {save_dir}")