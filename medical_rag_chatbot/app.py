import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.retrievers import PubMedRetriever, ArxivRetriever
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
import tiktoken

# Load environment variables
load_dotenv()

# --- Page Configuration ---
st.set_page_config(
    page_title="MediPulse AI - Advanced Medical RAG",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Custom CSS for Premium Look ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
    }
    
    .main-header {
        font-size: 3rem;
        font-weight: 600;
        background: linear-gradient(90deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .sub-header {
        font-size: 1.2rem;
        color: #94a3b8;
        margin-bottom: 2rem;
    }
    
    .chat-bubble {
        padding: 1.5rem;
        border-radius: 1rem;
        margin-bottom: 1rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
    }
    
    .user-bubble {
        background: rgba(56, 189, 248, 0.1);
        border-left: 5px solid #38bdf8;
    }
    
    .ai-bubble {
        background: rgba(129, 140, 248, 0.1);
        border-left: 5px solid #818cf8;
    }
    
    .source-card {
        background: rgba(255, 255, 255, 0.05);
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
        margin-top: 0.5rem;
    }
    
    /* Animation for the title */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(-20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .animate-fade {
        animation: fadeIn 1s ease-out;
    }
</style>
""", unsafe_allow_html=True)

# --- App Logic ---

@st.cache_resource
def get_retrievers():
    """Initializes multiple medical/science retrievers."""
    return {
        "pubmed": PubMedRetriever(),
        "arxiv": ArxivRetriever(load_max_docs=3),
        "wiki": WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
    }

@st.cache_resource
def get_embeddings():
    """Initializes the embedding model."""
    # Using a high-quality, lightweight model
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def initialize_rag_chain():
    """Sets up the RAG chain with Groq and Multi-Source retrieval."""
    llm = ChatGroq(
        model_name="llama-3.3-70b-versatile",
        temperature=0.2,
        groq_api_key=os.getenv("GROQ_API_KEY")
    )
    
    # We will use a custom retrieval logic instead of a single retriever
    # to handle multi-source and connectivity fallbacks better
    return None, llm

def fetch_multi_source_context(query, retrievers):
    """Fetches context from PubMed, Arxiv, and Wikipedia with timeout handling."""
    import concurrent.futures
    
    def fetch_with_timeout(func, *args, timeout_seconds=10):
        """Execute function with timeout using thread pool."""
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(func, *args)
            try:
                return future.result(timeout=timeout_seconds)
            except concurrent.futures.TimeoutError:
                print(f"Operation timed out after {timeout_seconds} seconds")
                return None
            except Exception as e:
                print(f"Error: {e}")
                return None
    
    context_docs = []
    
    # 1. Try PubMed with timeout
    pubmed_result = fetch_with_timeout(retrievers["pubmed"].get_relevant_documents, query, timeout_seconds=10)
    if pubmed_result:
        context_docs.extend(pubmed_result)
        
    # 2. Try Arxiv with timeout
    arxiv_result = fetch_with_timeout(retrievers["arxiv"].get_relevant_documents, query, timeout_seconds=10)
    if arxiv_result:
        context_docs.extend(arxiv_result)
        
    # 3. Try Wikipedia with timeout
    wiki_result = fetch_with_timeout(retrievers["wiki"].run, query, timeout_seconds=10)
    if wiki_result:
        from langchain_core.documents import Document
        context_docs.append(Document(page_content=wiki_result, metadata={"Title": "Wikipedia Summary", "Source": "Wikipedia"}))
        
    return context_docs

def initialize_qa_chain(llm):
    """Initializes the final QA chain."""
    system_prompt = (
        "Role: You are MediPulse AI, an elite Medical Research & Diagnostic Strategy Assistant. "
        "Goal: Provide high-quality, research-backed medical insights using the provided clinical context. "
        
        "CRITICAL INSTRUCTIONS: "
        "1. GROUNDING: Prioritize information found in the provided context from PubMed, Arxiv, and Wikipedia. "
        "2. STRUCTURE: Use markdown headings, bullet points, and bold text to make your response highly readable and structured. "
        "3. CITATION: When mentioning a fact from the context, try to reference the source (e.g., 'According to PubMed research...'). "
        "4. MISSING INFO: If the provided context doesn't contain the answer, explicitly state: 'Based on the specific research documents retrieved...' then transition to your broader medical training while maintaining high clinical accuracy. "
        "5. TONE: Maintain a professional, objective, and empathetic tone. Avoid overly alarmist language. "
        "6. DISCLAIMER: Always end your response with a clear bold disclaimer: 'Disclaimer: I am an AI, not a doctor. This information is for research purposes only. Please consult a healthcare professional for any medical concerns.' "

        "Context: {context}"
    )
    
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    return create_stuff_documents_chain(llm, qa_prompt)

def count_tokens(text: str) -> int:
    """Helper to count tokens (approximate)."""
    encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))

# --- UI Setup ---

def main():
    st.markdown('<h1 class="main-header animate-fade">⚕️ MediPulse AI</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Advanced Medical Research & Diagnostics Assistant powered by PubMed & Llama 3.3</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([8, 2])
    with col2:
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.session_state.chat_history = []
            st.rerun()
    
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


    # Display Chat History
    for message in st.session_state.messages:
        role_class = "user-bubble" if message["role"] == "user" else "ai-bubble"
        st.markdown(f'<div class="chat-bubble {role_class}">{message["content"]}</div>', unsafe_allow_html=True)
        
        if message["role"] == "assistant" and "sources" in message:
            with st.expander("View Research Sources"):
                for src in message["sources"]:
                    st.markdown(f"""
                    <div class="source-card">
                        <strong>{src.metadata.get('Title', 'No Title')}</strong><br>
                        <small>PMID: {src.metadata.get('ArticleId', 'N/A')}</small>
                    </div>
                    """, unsafe_allow_html=True)

    # Input area
    if prompt := st.chat_input("Ask a medical question (e.g., 'What are the latest treatments for Glaucoma?')"):
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.markdown(f'<div class="chat-bubble user-bubble">{prompt}</div>', unsafe_allow_html=True)
        
        # Process Multi-Source RAG
        with st.spinner("Searching PubMed, Arxiv, and Wikipedia..."):
            try:
                _, llm = initialize_rag_chain()
                retrievers = get_retrievers()
                qa_chain = initialize_qa_chain(llm)
                
                # Reformulate question if history exists
                standalone_query = prompt
                if st.session_state.chat_history:
                    condense_prompt = f"""Given the following conversation and a follow-up question, rephrase the follow-up question to be a standalone question.
                    Chat History: {st.session_state.chat_history}
                    Follow-up Question: {prompt}
                    Standalone Question:"""
                    standalone_query = llm.invoke(condense_prompt).content
                
                # Fetch documents using reformulated query
                sources = fetch_multi_source_context(standalone_query, retrievers)
                
                if sources:
                    # RAG Mode
                    response = qa_chain.invoke({
                        "input": prompt,
                        "chat_history": st.session_state.chat_history,
                        "context": sources
                    })
                    full_response = response
                    
                    # Calculate technical metrics
                    total_context_text = "\n".join([doc.page_content for doc in sources])
                    token_count = count_tokens(total_context_text)
                    
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": full_response,
                        "sources": sources,
                        "token_count": token_count
                    })
                    st.info(f"📊 **Multi-Source Metadata**: Processed ~{token_count} tokens from {len(sources)} unique documents.")
                else:
                    # Fallback Mode
                    st.warning("⚠️ All external sources unreachable. Falling back to internal AI knowledge.")
                    fallback_response = llm.invoke(st.session_state.chat_history + [("human", prompt)])
                    full_response = fallback_response.content
                    
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": full_response,
                        "sources": [],
                        "token_count": 0
                    })

                st.session_state.chat_history.extend([
                    ("human", prompt),
                    ("ai", full_response)
                ])
                
                st.markdown(f'<div class="chat-bubble ai-bubble">{full_response}</div>', unsafe_allow_html=True)
                
                if sources:
                    with st.expander("View Multi-Source Citations"):
                        for src in sources:
                            title = src.metadata.get('Title') or src.metadata.get('title') or "Untitled"
                            source_type = src.metadata.get('Source') or ("Arxiv" if 'Published' in src.metadata else "PubMed")
                            st.markdown(f"""
                            <div class="source-card">
                                <span style="color:#818cf8; font-weight:bold;">[{source_type}]</span> <strong>{title}</strong><br>
                                <small>{src.page_content[:200]}...</small>
                            </div>
                            """, unsafe_allow_html=True)
                        
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")
                        
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")

if __name__ == "__main__":
    main()
