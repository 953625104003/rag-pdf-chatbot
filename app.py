import streamlit as st
import os
import tempfile
import hashlib

from dotenv import load_dotenv
from groq import Groq

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="RAG PDF Chatbot",
    page_icon="📄",
    layout="wide"
)

st.title("📄 RAG PDF Chatbot")
st.subheader("Upload a PDF and Ask Your Questions!")

# Initialize session state
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "pdf_hash" not in st.session_state:
    st.session_state.pdf_hash = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# Sidebar
st.sidebar.title("⚙️ Settings")

api_key = os.getenv("GROQ_API_KEY")

st.sidebar.info("AI Model: Llama 3.3 70B")

st.sidebar.markdown("### How it works")
st.sidebar.write("""
1. Upload PDF
2. Extract PDF text
3. Split text into chunks
4. Create embeddings
5. Search relevant content
6. Generate AI answers
""")

if st.sidebar.button("Clear Chat / Upload New PDF"):
    st.session_state.vector_db = None
    st.session_state.pdf_hash = None
    st.session_state.messages = []
    st.rerun()


# Load PDF
def load_pdf(uploaded_file):

    with tempfile.NamedTemporaryFile(
        delete=False, suffix=".pdf"
    ) as temp_file:

        temp_file.write(uploaded_file.getvalue())
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        documents = loader.load()
        return documents

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


# Create Vector Database
def create_vector_db(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No readable text found in this PDF.")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_db = FAISS.from_documents(
        chunks,
        embeddings
    )

    return vector_db, chunks


# Generate Answer
def get_answer(question, vector_db):

    results = vector_db.similarity_search(
        question,
        k=3
    )

    context = "\n\n".join(
        [doc.page_content for doc in results]
    )

    client = Groq(api_key=api_key)

    prompt = f"""
    You are a helpful PDF assistant.

    Answer ONLY using the information in the context.

    If the answer is not available, say:
    Not found in this PDF.

    Give answers in simple English.

    Context:
    {context}

    Question:
    {question}
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
    
    )

    answer = response.choices[0].message.content

    return answer, results


# Main Application
uploaded_file = st.file_uploader(
    "📂 Upload your PDF document",
    type=["pdf"]
)

if uploaded_file:

    current_hash = hashlib.md5(
        uploaded_file.getvalue()
    ).hexdigest()

    if current_hash != st.session_state.pdf_hash:

        st.session_state.vector_db = None
        st.session_state.messages = []

        if not api_key:
            st.warning("Please configure your Groq API Key in .env")
        else:
            try:
                with st.spinner("Reading your PDF..."):

                    documents = load_pdf(uploaded_file)

                    vector_db, chunks = create_vector_db(documents)

                    st.session_state.vector_db = vector_db
                    st.session_state.pdf_hash = current_hash

                    st.success(
                        f"PDF Loaded! {len(chunks)} chunks ready."
                    )

                    st.info(
                        f"Total Pages: {len(documents)}"
                    )

            except Exception as error:
                st.error(f"PDF Processing Error: {error}")

    if st.session_state.vector_db is not None:

        st.success("Your PDF is ready! Ask a question below.")

        question = st.text_input(
            "Ask a question about this PDF:"
        )

        if st.button("Get Answer"):

            if question.strip():

                try:
                    with st.spinner("AI is thinking..."):

                        answer, sources = get_answer(
                            question,
                            st.session_state.vector_db
                        )

                    st.markdown("### 🤖 AI Answer")
                    st.write(answer)

                    st.markdown("### 📚 Sources")

                    for source in sources:

                        page = source.metadata.get(
                            "page", 0
                        ) + 1

                        with st.expander(f"Page {page}"):

                            st.write(
                                source.page_content[:150]
                            )

                except Exception as error:
                    st.error(f"AI Error: {error}")

            else:
                st.warning("Please enter a question.")

else:
    st.info("Upload a PDF to start!")