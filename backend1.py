from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, OllamaLLM

def process_pdf_and_build_index(pdf_file, chunk_size=500, chunk_overlap=50):
    loader = PyPDFLoader(pdf_file)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(documents)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    faiss_index = FAISS.from_documents(chunks, embeddings)

    return chunks, faiss_index


def retrieve_top_k_chunks_faiss(query, chunks, faiss_index, k=3):
    retriever = faiss_index.as_retriever(search_kwargs={"k": k})
    docs = retriever.get_relevant_documents(query)
    context = "\n\n".join([doc.page_content for doc in docs])
    return context


def generate_answer_with_ollama(query, context):
    llm = OllamaLLM(model="deepseek-r1:8b") 

    prompt = f"""
    You are a helpful assistant. Answer the question based only on the context below.
    If the answer is not present in the context, reply "I don't know."

    Context:
    {context}

    Question: {query}

    Answer:
    """

    response = llm.invoke(prompt)
    return response


if __name__ == "__main__":
    pdf_file = "example.pdf"
    chunks, faiss_index = process_pdf_and_build_index(pdf_file)
    query = "What is the main topic of this PDF?"
    context = retrieve_top_k_chunks_faiss(query, chunks, faiss_index)
    answer = generate_answer_with_ollama(query, context)
    print("Answer:", answer)
