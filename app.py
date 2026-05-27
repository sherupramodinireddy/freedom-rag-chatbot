import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from dotenv import load_dotenv
import os
from openai import OpenAI

# Load env
load_dotenv()

# Page setup
st.set_page_config(
    page_title="Freedom Movement Chatbot",
    page_icon="🇮🇳",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>

.stApp {
    background: linear-gradient(to right, #0f2027, #203a43, #2c5364);
    color: white;
}

.main-title {
    text-align: center;
    font-size: 50px;
    font-weight: bold;
    color: #FFD700;
}

.sub-text {
    text-align: center;
    font-size: 20px;
    color: #E0E0E0;
    margin-bottom: 30px;
}

.question-box {
    background-color: rgba(255,255,255,0.08);
    padding: 20px;
    border-radius: 15px;
}

.answer-box {
    background-color: rgba(0,0,0,0.4);
    padding: 25px;
    border-radius: 15px;
    border-left: 5px solid #FFD700;
    margin-top: 20px;
}

footer {
    text-align: center;
    color: gray;
    margin-top: 50px;
}

</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    '<div class="main-title">🇮🇳 Indian Freedom Movement Chatbot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-text">RAG-based AI chatbot using Hugging Face + FAISS + Groq</div>',
    unsafe_allow_html=True
)

# Sidebar
with st.sidebar:

    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/1/17/Ashoka_Chakra.svg",
        width=150
    )

    st.title("📚 About")

    st.write("""
    This chatbot answers questions from
    Indian Freedom Movement documents
    using RAG architecture.

    ### Technologies Used
    - Streamlit
    - Hugging Face
    - FAISS
    - Groq LLM
    - LangChain
    """)

    st.success("PDF Loaded Successfully ✅")

# Load PDF and embeddings
@st.cache_resource
def load_rag():

    pdf = PdfReader("data/freedom.pdf")

    text = ""

    for page in pdf.pages:
        content = page.extract_text()

        if content:
            text += content

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_text(text)

    embedding_model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    embeddings = embedding_model.encode(chunks)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(np.array(embeddings))

    return chunks, embedding_model, index

# Loading animation
with st.spinner("Loading AI model and processing PDF..."):

    chunks, embedding_model, index = load_rag()

# Question section
st.markdown('<div class="question-box">', unsafe_allow_html=True)

question = st.text_input(
    "🔍 Ask your question",
    placeholder="Example: Explain Quit India Movement"
)

st.markdown('</div>', unsafe_allow_html=True)

# Answer generation
if question:

    with st.spinner("Searching historical records..."):

        question_embedding = embedding_model.encode([question])

        D, I = index.search(
            np.array(question_embedding),
            k=3
        )

        context = ""

        for i in I[0]:
            context += chunks[i] + "\n"

        client = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1"
        )

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "system",
                    "content": "Answer only from provided context."
                },
                {
                    "role": "user",
                    "content": f"""
                    Context:
                    {context}

                    Question:
                    {question}
                    """
                }
            ]
        )

        answer = response.choices[0].message.content

        # Display answer
        st.markdown(
            f"""
            <div class="answer-box">
            <h3>📖 Answer</h3>
            <p>{answer}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Retrieved chunks
        with st.expander("📚 Retrieved Context"):

            st.write(context)

# Footer
st.markdown("""
<footer>
Built with ❤️ using Streamlit, Hugging Face, FAISS and Groq
</footer>
""", unsafe_allow_html=True)