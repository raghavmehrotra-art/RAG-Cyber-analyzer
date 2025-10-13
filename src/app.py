import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["GRPC_ENABLE_FORK_SUPPORT"] = "0"
import streamlit as st
import fitz  # PyMuPDF
import tempfile
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from retrieve_context import get_relevant_chunks
from generate_answer import answer_with_context

# Page configuration
st.set_page_config(
    page_title="CyberSec RAG Analyzer",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f2937;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #6b7280;
        margin-bottom: 2rem;
    }
    .info-box {
        background-color: #f3f4f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #3b82f6;
        margin: 1rem 0;
    }
    .context-card {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 1px solid #e5e7eb;
        margin: 1rem 0;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.1);
    }
    .answer-box {
        background-color: #ecfdf5;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #10b981;
        margin: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Helper functions for PDF processing
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

def chunk_text(text, chunk_size=400):
    """Split text into chunks by word count"""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i+chunk_size]))
    return chunks

def extract_text_from_pdf(pdf_file):
    """Extract text from uploaded PDF file"""
    try:
        # Save uploaded file to temporary location
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(pdf_file.read())
            tmp_path = tmp_file.name
        
        # Extract text using PyMuPDF
        doc = fitz.open(tmp_path)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        
        # Clean up temp file
        os.unlink(tmp_path)
        return text
    except Exception as e:
        st.error(f"Error extracting text from PDF: {e}")
        return None

def process_uploaded_pdfs(uploaded_files):
    """Process uploaded PDFs and create embeddings"""
    model = load_embedding_model()
    all_chunks = []
    all_metadata = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for idx, pdf_file in enumerate(uploaded_files):
        status_text.text(f"Processing {pdf_file.name}...")
        
        # Extract text
        text = extract_text_from_pdf(pdf_file)
        if text:
            # Chunk the text
            chunks = chunk_text(text)
            for chunk in chunks:
                all_chunks.append(chunk)
                all_metadata.append({"source": pdf_file.name})
        
        progress_bar.progress((idx + 1) / len(uploaded_files))
    
    status_text.text("Creating embeddings...")
    
    if all_chunks:
        # Create embeddings
        embeddings = model.encode(all_chunks, convert_to_numpy=True)
        
        # Create FAISS index
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings)
        
        status_text.empty()
        progress_bar.empty()
        
        return index, all_chunks, all_metadata, model
    else:
        status_text.empty()
        progress_bar.empty()
        return None, None, None, None

def search_uploaded_docs(query, index, texts, metadata, model, top_k=3):
    """Search through uploaded documents"""
    q_emb = model.encode([query])
    q_emb = np.asarray(q_emb, dtype=np.float32)
    if q_emb.ndim == 1:
        q_emb = q_emb.reshape(1, -1)
    
    n = index.ntotal
    if n == 0:
        return []
    
    k = min(int(top_k), n)
    D, I = index.search(q_emb, k)
    return [(texts[i], metadata[i]) for i in I[0] if i >= 0]

# Initialize session state
if 'uploaded_index' not in st.session_state:
    st.session_state.uploaded_index = None
if 'uploaded_texts' not in st.session_state:
    st.session_state.uploaded_texts = None
if 'uploaded_metadata' not in st.session_state:
    st.session_state.uploaded_metadata = None
if 'uploaded_model' not in st.session_state:
    st.session_state.uploaded_model = None
if 'uploaded_filenames' not in st.session_state:
    st.session_state.uploaded_filenames = []

# Sidebar with project information and upload
with st.sidebar:
    st.markdown("### About This Project")
    st.markdown("""
    **CyberSec RAG Analyzer** is a Retrieval-Augmented Generation system designed for 
    intelligent cybersecurity document analysis.
    """)
    
    st.markdown("---")
    st.markdown("### Upload PDFs")
    st.markdown("Upload your security reports for instant analysis:")
    
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type="pdf",
        accept_multiple_files=True,
        help="Upload one or more PDF files to analyze"
    )
    
    if uploaded_files:
        if st.button("Process Uploaded PDFs", type="primary", use_container_width=True):
            index, texts, metadata, model = process_uploaded_pdfs(uploaded_files)
            if index:
                st.session_state.uploaded_index = index
                st.session_state.uploaded_texts = texts
                st.session_state.uploaded_metadata = metadata
                st.session_state.uploaded_model = model
                st.session_state.uploaded_filenames = [f.name for f in uploaded_files]
                st.success(f"Processed {len(uploaded_files)} PDF(s) with {len(texts)} chunks")
            else:
                st.error("Failed to process PDFs. Please check the files.")
    
    if st.session_state.uploaded_filenames:
        st.markdown("**Currently loaded PDFs:**")
        for filename in st.session_state.uploaded_filenames:
            st.markdown(f"- {filename}")
        
        if st.button("Clear Uploaded PDFs", use_container_width=True):
            st.session_state.uploaded_index = None
            st.session_state.uploaded_texts = None
            st.session_state.uploaded_metadata = None
            st.session_state.uploaded_model = None
            st.session_state.uploaded_filenames = []
            st.rerun()
    
    st.markdown("---")
    st.markdown("### Technology Stack")
    st.markdown("""
    - **Semantic Search**: sentence-transformers (all-MiniLM-L6-v2)
    - **Vector Database**: FAISS (Facebook AI Similarity Search)
    - **Language Model**: BART (facebook/bart-large-cnn)
    - **Framework**: Streamlit
    """)
    
    st.markdown("---")
    st.markdown("### How It Works")
    st.markdown("""
    1. **Document Processing**: Security reports are chunked and embedded
    2. **Semantic Retrieval**: Your query finds relevant document chunks
    3. **Answer Generation**: BART generates contextual answers
    4. **Source Attribution**: View exact sources used
    """)
    
    st.markdown("---")
    st.markdown("### Features")
    st.markdown("""
    - Upload PDFs directly in the browser
    - Local processing (no external APIs)
    - Context-aware responses
    - Source transparency
    - Fast semantic search
    """)

# Main content
st.markdown('<p class="main-header">Cybersecurity Q&A System</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Ask questions about your security reports and get AI-powered answers with source attribution</p>', unsafe_allow_html=True)

# Metrics row
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Model", "BART Large CNN", "Transformer-based")
with col2:
    st.metric("Search Method", "Semantic", "Vector similarity")
with col3:
    st.metric("Response Type", "Grounded", "Source-attributed")
with col4:
    doc_count = len(st.session_state.uploaded_filenames) if st.session_state.uploaded_filenames else 0
    st.metric("Uploaded Docs", doc_count, "Active")

st.markdown("---")

# Query input
query = st.text_input(
    "Enter your cybersecurity question:",
    placeholder="e.g., What vulnerabilities were found in the firewall?",
    help="Ask any question about your indexed security documents"
)

# Search source selection
col_opt1, col_opt2 = st.columns(2)
with col_opt1:
    search_existing = st.checkbox("Search existing documents", value=True, help="Search pre-indexed documents")
with col_opt2:
    search_uploaded = st.checkbox(
        "Search uploaded PDFs", 
        value=True if st.session_state.uploaded_filenames else False,
        disabled=not st.session_state.uploaded_filenames,
        help="Search recently uploaded PDF documents"
    )

col_btn1, col_btn2 = st.columns([1, 5])
with col_btn1:
    search_button = st.button("Analyze Query", type="primary", use_container_width=True)

if search_button and query:
    with st.spinner("Analyzing security documents..."):
        all_chunks = []
        
        # Search existing documents
        if search_existing:
            try:
                existing_chunks = get_relevant_chunks(query, top_k=3)
                all_chunks.extend(existing_chunks)
            except Exception as e:
                st.warning(f"Could not search existing documents: {e}")
        
        # Search uploaded documents
        if search_uploaded and st.session_state.uploaded_index:
            try:
                uploaded_chunks = search_uploaded_docs(
                    query, 
                    st.session_state.uploaded_index,
                    st.session_state.uploaded_texts,
                    st.session_state.uploaded_metadata,
                    st.session_state.uploaded_model,
                    top_k=3
                )
                all_chunks.extend(uploaded_chunks)
            except Exception as e:
                st.warning(f"Could not search uploaded documents: {e}")
        
        chunks = all_chunks
        
        if not chunks:
            if not search_existing and not search_uploaded:
                st.warning("Please select at least one search source (existing documents or uploaded PDFs).")
            else:
                st.warning("No relevant context found. Try uploading PDFs or ensure embeddings are built.")
            context = ""
        else:
            # Sort by relevance and limit to top results
            context = "\n\n".join([c[0] for c in chunks[:5]])
        
        try:
            answer = answer_with_context(context, query)
        except Exception as e:
            answer = None
            st.error(f"Error generating answer: {e}")
    
    # Display answer
    st.markdown("### Generated Answer")
    if answer:
        st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)
    else:
        st.error("Unable to generate an answer. Please try rephrasing your question.")
    
    # Display context sources
    if chunks:
        st.markdown("---")
        st.markdown("### Retrieved Context Sources")
        st.caption(f"Found {len(chunks)} relevant document chunks")
        
        for idx, (chunk_text, meta) in enumerate(chunks[:5], 1):
            src = meta.get('source', 'unknown') if isinstance(meta, dict) else 'unknown'
            
            # Determine if from uploaded or existing
            if st.session_state.uploaded_filenames and src in st.session_state.uploaded_filenames:
                source_type = "Uploaded PDF"
            else:
                source_type = "Existing Document"
            
            with st.expander(f"Source {idx}: {src} ({source_type})", expanded=(idx == 1)):
                st.markdown(f'<div class="context-card">{chunk_text[:500]}...</div>', unsafe_allow_html=True)
                st.caption(f"Source document: {src} | Type: {source_type}")
elif query and not search_button:
    st.info("Click 'Analyze Query' to search and generate an answer.")
else:
    # Show helpful info when no query
    if not st.session_state.uploaded_filenames:
        st.info("Upload PDF files using the sidebar to get started, or use the existing indexed documents.")

# Footer
st.markdown("---")
st.caption("RAG-based Cybersecurity Analyzer | Powered by BART + FAISS + Sentence Transformers | Upload PDFs for instant analysis")
