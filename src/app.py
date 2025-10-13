import streamlit as st
from retrieve_context import get_relevant_chunks
from generate_answer import answer_with_context

st.set_page_config(page_title="CyberSec RAG - BART", layout="wide")
st.title(" Cyber Security Q&A (RAG + BART)")

query = st.text_input("Ask a question about your company security reports:")
if st.button("Get Answer") and query:
    with st.spinner("Retrieving relevant info..."):
        chunks = get_relevant_chunks(query, top_k=3)
        context = "\n\n".join([c[0] for c in chunks])
        answer = answer_with_context(context, query)
    st.subheader("Answer:")
    st.write(answer)

    st.subheader("Context Used:")
    for c, meta in chunks:
        st.markdown(f"> **{meta['source']}**: {c[:300]}...")
