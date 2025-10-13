import os
import numpy as np
import faiss
faiss.omp_set_num_threads(1)
from functools import lru_cache
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(__file__)
INDEX_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "embeddings", "faiss_index"))

@lru_cache(maxsize=1)
def _load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

@lru_cache(maxsize=1)
def _load_resources():
    index_path = os.path.join(INDEX_DIR, "cyber_index.faiss")
    texts_path = os.path.join(INDEX_DIR, "texts.npy")
    meta_path = os.path.join(INDEX_DIR, "metadata.npy")
    if not (os.path.exists(index_path) and os.path.exists(texts_path) and os.path.exists(meta_path)):
        return None, None, None
    index = faiss.read_index(index_path)
    texts = np.load(texts_path, allow_pickle=True)
    metadata = np.load(meta_path, allow_pickle=True)
    return index, texts, metadata

def get_relevant_chunks(query, top_k=3):
    index, texts, metadata = _load_resources()
    if index is None:
        return []
    model = _load_model()
    q_emb = model.encode([query])
    if isinstance(q_emb, list):
        q_emb = np.array(q_emb)
    q_emb = np.asarray(q_emb, dtype=np.float32)
    if q_emb.ndim == 1:
        q_emb = q_emb.reshape(1, -1)
    n = index.ntotal
    if n == 0:
        return []
    k = min(int(top_k) if top_k else 3, n)
    D, I = index.search(q_emb, k)
    return [(texts[i], metadata[i]) for i in I[0] if i >= 0]

if __name__ == "__main__":
    print(get_relevant_chunks("What is the vulnerability found in firewall?"))
