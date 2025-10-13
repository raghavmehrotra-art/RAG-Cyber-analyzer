import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

INDEX_DIR = "embeddings/faiss_index"
model = SentenceTransformer('all-MiniLM-L6-v2')

index = faiss.read_index(f"{INDEX_DIR}/cyber_index.faiss")
texts = np.load(f"{INDEX_DIR}/texts.npy", allow_pickle=True)
metadata = np.load(f"{INDEX_DIR}/metadata.npy", allow_pickle=True)

def get_relevant_chunks(query, top_k=3):
    q_emb = model.encode([query])
    D, I = index.search(q_emb, top_k)
    return [(texts[i], metadata[i]) for i in I[0]]

if __name__ == "__main__":
    print(get_relevant_chunks("What is the vulnerability found in firewall?"))
