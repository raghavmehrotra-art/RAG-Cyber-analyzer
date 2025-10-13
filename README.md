# 🛡️ CyberSec RAG — Cybersecurity Q&A using BART + Vector Search

A Retrieval-Augmented Generation (RAG) pipeline that lets your company **query cybersecurity PDFs** and get **accurate, contextual answers** powered by 🤖 **BART** and semantic search.

> Upload internal cybersecurity documents → 🧠 Index them with embeddings → 💬 Ask questions → ✨ Get intelligent, grounded answers.

---

## Features

- Upload your own **cybersecurity PDFs**
- Automatic **text extraction** and **chunking**
- Semantic search using `sentence-transformers` + FAISS
- Context-aware answers using `facebook/bart-large-cnn`
- All data stays **local** — no external API required
- Simple, elegant **Streamlit** interface

---

## Project Structure

RAG-Cyber-analyzer/
│
├── data/
│ ├── raw_pdfs/ # your company PDFs
│ └── processed_texts/ # extracted text files
│
├── embeddings/
│ └── faiss_index/ # vector database files
│
├── src/
│ ├── extract_text.py # PDF → clean text
│ ├── create_embeddings.py # chunk text + make embeddings
│ ├── retrieve_context.py # semantic search layer
│ ├── generate_answer.py # BART model for answers
│ └── app.py # Streamlit UI
│
├── requirements.txt
└── README.md

### Install Required Packages
```pip install torch transformers sentence-transformers faiss-cpu pymupdf streamlit```

### Install the backwards-compatible tf-keras package and uninstall Keras 3 if needed.
```pip uninstall keras -y```
```pip install tf-keras```

### Run this app
```streamlit run src/app.py```

### 1. Clone the Repository
```git clone https://github.com/yourusername/cyber-rag-bart.git
   cd cyber-rag-bart
```
### 2. Create a Virtual Environment (Recommended)
```python3 -m venv ragenv
   source ragenv/bin/activate          # On Windows: ragenv\Scripts\activate
```

### 3. Install Dependencies
```pip install --upgrade pip
   pip install -r requirements.txt
```
