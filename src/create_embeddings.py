import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

TEXT_DIR = "data/processed_texts"
INDEX_DIR = "embeddings/faiss_index"
os.makedirs(INDEX_DIR, exist_ok=True)

model = SentenceTransformer('all-MiniLM-L6-v2')
texts = []
metadata = []

def chunk_text(text, chunk_size=400):
    words = text.split()
    for i in range(0, len(words), chunk_size):
        yield " ".join(words[i:i+chunk_size])

for file in os.listdir(TEXT_DIR):
    if file.endswith(".txt"):
        with open(os.path.join(TEXT_DIR, file), encoding="utf-8") as f:
            content = f.read()
            for chunk in chunk_text(content):
                texts.append(chunk)
                metadata.append({"source": file})

embeddings = model.encode(texts, convert_to_numpy=True)
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

faiss.write_index(index, os.path.join(INDEX_DIR, "cyber_index.faiss"))
np.save(os.path.join(INDEX_DIR, "texts.npy"), np.array(texts, dtype=object))
np.save(os.path.join(INDEX_DIR, "metadata.npy"), np.array(metadata, dtype=object))

print(f" Created FAISS index with {len(texts)} chunks.")
