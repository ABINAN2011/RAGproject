import streamlit as st
from backend1 import process_pdf_and_build_index, retrieve_top_k_chunks_faiss, generate_answer_with_ollama
import tempfile

st.set_page_config(page_title="PDF Q&A chatbot", layout="wide")
st.title("PDF Question Answering chatbot")
 

uploaded_pdf = st.file_uploader("Upload a PDF file...", type=["pdf"])


user_query = st.text_input("Enter your question about the PDF:")

if uploaded_pdf is not None and user_query:

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_pdf.read())
        pdf_path = tmp_file.name

    with st.spinner("Processing PDF and building embeddings..."):
        chunks, faiss_index = process_pdf_and_build_index(pdf_path)

    with st.spinner("Retrieving relevant information..."):
        context = retrieve_top_k_chunks_faiss(user_query, chunks, faiss_index)

    with st.spinner("thinking..."):
        answer = generate_answer_with_ollama(user_query, context)



    st.subheader("Answer:")
    st.write(answer)
  