import os
from typing import TypedDict,Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph , START , END
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_community. vectorstores import FAISS
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

st.set_page_config(
    page_title="CyberSage",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
    --ink: #0d1b2a;
    --ink-soft: #16293d;
    --ink-line: #243b53;
    --paper: #f3f6f9;
    --card: #ffffff;
    --line: #d9e1e9;
    --text: #1b2a3a;
    --muted: #5d6f82;
    --signal: #0b8a8c;
    --signal-dark: #076b6d;
    --signal-wash: #e3f3f3;
}

html, body, [class*="css"], .stApp {
    font-family: 'Manrope', sans-serif;
    color: var(--text);
}
.stApp { background: var(--paper); }

/* hide default chrome */
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding-top: 2.2rem; padding-bottom: 7rem; max-width: 60rem; }

/* ---------------- sidebar ---------------- */
section[data-testid="stSidebar"] {
    background: var(--ink);
    border-right: 1px solid var(--ink-line);
}
section[data-testid="stSidebar"] * { color: #d5e0ea; }
section[data-testid="stSidebar"] .block-container { padding-top: 2rem; }

.brand-mark {
    display: flex; align-items: center; gap: 0.75rem; margin-bottom: 0.3rem;
}
.brand-glyph {
    width: 38px; height: 38px; border-radius: 9px;
    background: var(--signal);
    display: flex; align-items: center; justify-content: center;
    box-shadow: inset 0 0 0 2px rgba(255,255,255,0.18);
}
.brand-glyph svg { width: 22px; height: 22px; }
.brand-name {
    font-size: 1.45rem; font-weight: 800; letter-spacing: -0.02em; color: #ffffff !important;
}
.brand-tag { font-size: 0.82rem; color: #8aa0b5 !important; margin-bottom: 1.6rem; line-height: 1.45; }

.side-title {
    font-size: 0.8rem; font-weight: 700; color: #8aa0b5 !important;
    letter-spacing: 0.04em; margin: 1.4rem 0 0.7rem 0;
}
.src {
    border-left: 3px solid var(--signal);
    background: var(--ink-soft);
    border-radius: 0 8px 8px 0;
    padding: 0.7rem 0.85rem; margin-bottom: 0.6rem;
}
.src.muted { border-left-color: #4b6178; }
.src b { display: block; font-size: 0.88rem; color: #ffffff !important; margin-bottom: 0.15rem; }
.src span { font-size: 0.78rem; color: #8aa0b5 !important; line-height: 1.4; display: block; }

section[data-testid="stSidebar"] .stButton > button {
    width: 100%; background: transparent; color: #d5e0ea;
    border: 1px solid var(--ink-line); border-radius: 8px;
    font-weight: 600; font-size: 0.86rem; padding: 0.55rem 0.8rem;
    transition: background 0.15s, border-color 0.15s;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: var(--ink-soft); border-color: var(--signal); color: #ffffff;
}

/* ---------------- hero ---------------- */
.hero { padding: 1.2rem 0 1.8rem 0; }
.hero h1 {
    font-size: 2.7rem; line-height: 1.08; font-weight: 800;
    letter-spacing: -0.035em; color: var(--ink); margin: 0 0 0.9rem 0; max-width: 40rem;
}
.hero p { font-size: 1.04rem; color: var(--muted); line-height: 1.6; max-width: 36rem; margin: 0; }

.route-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.9rem; margin: 1.8rem 0 1.6rem 0; }
.route-card {
    background: var(--card); border: 1px solid var(--line); border-radius: 12px;
    padding: 1.05rem 1.1rem; position: relative; overflow: hidden;
}
.route-card::before {
    content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--signal);
}
.route-card h4 { margin: 0 0 0.3rem 0; font-size: 0.98rem; font-weight: 700; color: var(--ink); }
.route-card p { margin: 0 0 0.6rem 0; font-size: 0.84rem; color: var(--muted); line-height: 1.5; }
.route-card code {
    font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; color: var(--signal-dark);
    background: var(--signal-wash); padding: 0.15rem 0.45rem; border-radius: 4px;
}

.ask-title { font-size: 0.92rem; font-weight: 700; color: var(--ink); margin: 0.4rem 0 0.6rem 0; }

.main .stButton > button, div[data-testid="stMain"] .stButton > button {
    background: var(--card); color: var(--text); border: 1px solid var(--line);
    border-radius: 10px; text-align: left; font-weight: 600; font-size: 0.88rem;
    padding: 0.8rem 1rem; min-height: 4.4rem; width: 100%; line-height: 1.4;
    transition: border-color 0.15s, box-shadow 0.15s;
}
div[data-testid="stMain"] .stButton > button:hover {
    border-color: var(--signal); color: var(--signal-dark);
    box-shadow: 0 0 0 3px var(--signal-wash);
}

/* ---------------- header strip once chatting ---------------- */
.topbar {
    display: flex; align-items: baseline; justify-content: space-between;
    border-bottom: 1px solid var(--line); padding-bottom: 0.9rem; margin-bottom: 1.4rem;
}
.topbar h2 { margin: 0; font-size: 1.35rem; font-weight: 800; letter-spacing: -0.02em; color: var(--ink); }
.topbar span { font-size: 0.82rem; color: var(--muted); }

/* ---------------- chat ---------------- */
div[data-testid="stChatMessage"] {
    background: transparent; border: none; padding: 0.4rem 0; gap: 0;
}
div[data-testid="stChatMessage"] [data-testid^="stChatMessageAvatar"] { display: none; }

.who {
    font-size: 0.78rem; font-weight: 700; color: var(--muted); margin-bottom: 0.35rem; letter-spacing: 0.02em;
}
.user-bubble {
    background: var(--ink); color: #f1f5f9; border-radius: 14px 14px 4px 14px;
    padding: 0.85rem 1.1rem; font-size: 0.97rem; line-height: 1.55;
    max-width: 85%; margin-left: auto; width: fit-content;
}
.user-wrap { display: flex; flex-direction: column; align-items: flex-end; }

.answer {
    background: var(--card); border: 1px solid var(--line); border-radius: 4px 14px 14px 14px;
    padding: 1.2rem 1.4rem 0.6rem 1.4rem;
}
.answer p, .answer li { line-height: 1.7; font-size: 0.97rem; }

.trace {
    display: flex; align-items: center; flex-wrap: wrap; gap: 0.5rem;
    font-size: 0.78rem; margin-bottom: 0.7rem;
}
.trace .node {
    font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem;
    border: 1px solid var(--line); background: var(--card); color: var(--muted);
    padding: 0.2rem 0.55rem; border-radius: 5px;
}
.trace .node.hot { background: var(--signal-wash); border-color: var(--signal); color: var(--signal-dark); font-weight: 500; }
.trace .join { width: 18px; height: 1px; background: var(--line); }
.trace .src-name { color: var(--muted); margin-left: 0.4rem; }

div[data-testid="stExpander"] {
    border: 1px solid var(--line); border-radius: 10px; background: #fafcfd; margin-top: 0.6rem;
}
div[data-testid="stExpander"] summary { font-weight: 600; font-size: 0.86rem; }
.ctx {
    font-family: 'IBM Plex Mono', monospace; font-size: 0.76rem; line-height: 1.65;
    color: #33475b; white-space: pre-wrap; max-height: 20rem; overflow-y: auto;
}

/* ---------------- input ---------------- */
div[data-testid="stChatInput"] { background: transparent; }
div[data-testid="stChatInput"] > div {
    border: 1.5px solid var(--line); border-radius: 12px; background: var(--card);
}
div[data-testid="stChatInput"] > div:focus-within {
    border-color: var(--signal); box-shadow: 0 0 0 3px var(--signal-wash);
}
div[data-testid="stChatInput"] button { background: var(--signal); color: #fff; }

/* ---------------- forced text colors (works in light or dark theme) ---------------- */
div[data-testid="stMain"], div[data-testid="stMain"] p, div[data-testid="stMain"] li,
div[data-testid="stMain"] span, div[data-testid="stMain"] h1, div[data-testid="stMain"] h2,
div[data-testid="stMain"] h3, div[data-testid="stMain"] h4, div[data-testid="stMain"] strong,
div[data-testid="stMain"] td, div[data-testid="stMain"] th,
div[data-testid="stMarkdownContainer"], div[data-testid="stMarkdownContainer"] * {
    color: #000000;
}
div[data-testid="stMain"] code { color: #0d1b2a; background: #e9eef3; }
div[data-testid="stMain"] pre, div[data-testid="stMain"] pre code { color: #0d1b2a; background: #e9eef3; }

/* things that must stay light on dark backgrounds */
.user-bubble, .user-bubble * { color: #f1f5f9 !important; }
.hero h1 { color: #0d1b2a; }
.trace .node { color: #5d6f82; }
.trace .node.hot { color: #076b6d; }
.route-card code { color: #076b6d; }
.who, .src-name, .topbar span { color: #5d6f82 !important; }
.ctx { color: #1b2a3a !important; }

/* chat input box: white field, black text */
div[data-testid="stChatInput"] textarea,
div[data-testid="stChatInput"] input {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    caret-color: #000000;
    background: #ffffff !important;
}
div[data-testid="stChatInput"] textarea::placeholder {
    color: #5d6f82 !important;
    -webkit-text-fill-color: #5d6f82 !important;
}
div[data-testid="stBottom"], div[data-testid="stBottom"] > div { background: var(--paper) !important; }

/* error + spinner */
div[data-testid="stAlert"] { border-radius: 10px; }

@media (max-width: 760px) {
    .route-grid { grid-template-columns: 1fr; }
    .hero h1 { font-size: 2.1rem; }
    .user-bubble { max-width: 100%; }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
""",
    unsafe_allow_html=True,
)

# ===========================================================================
#                         BACKEND (your original code)
#   Only the typo / wiring fixes are changed; logic is the same.
#   Embeddings and retrievers are wrapped in st.cache_resource so the PDFs are
#   indexed once instead of on every click.
# ===========================================================================

@st.cache_resource(show_spinner="Loading the embedding model.")
def load_embeddings():
    return HuggingFaceEmbeddings(model_name ="sentence-transformers/all-MiniLM-L6-v2")

embeddings = load_embeddings()

#                           MAKING THE RETRIEVER

def build_retriever(pdf_path:str):
    loader = PyPDFLoader(pdf_path)
    document = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size = 800, chunk_overlap = 100)
    chunks = splitter.split_documents(document)

    vectorstore = FAISS.from_documents(chunks,embeddings)

    return vectorstore.as_retriever(search_kwargs = {'k':4})


# The PDFs sit in the same folder as this file.
DOCS_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource(show_spinner="Indexing the three PDF documents. This takes a minute on first launch.")
def load_retrievers():
    return (
        build_retriever(os.path.join(DOCS_DIR, "CSIT_III-II_CRYPTOGRAPHY AND NETWORK SECURITY DIGITAL NOTES (1).pdf")),
        build_retriever(os.path.join(DOCS_DIR, "OWASP_Testing_Guide_v4.pdf")),
        build_retriever(os.path.join(DOCS_DIR, "Federal_Government_Cybersecurity_Incident_and_Vulnerability_Response_Playbooks_508C.pdf")),
    )

try:
    network_retriever, owasp_retriever, incident_retriever = load_retrievers()
except Exception as _exc:
    st.error(
        "The documents could not be loaded. Check that the three PDFs are in the same "
        f"folder as app.py.\n\nDetails: {_exc}"
    )
    st.stop()


llm = ChatGroq(model= "openai/gpt-oss-120b", temperature=0.4)

#                               MAKING STATE NOW

class State(TypedDict):
    messages: Annotated[list, add_messages]
    query_type: str
    retrieved_context: str


#                               NODES GENERATION


# FIRST NODE
def classifier_node(state : State)->dict:
    """ IT WILL CLASSIFY THE USERS CYBERSECURITY QUERY"""

    last_message = state["messages"][-1].content

    prompt = (
        "Classify the following cybersecurity query into exactly "
        "one category: 'network', 'owasp', 'incident', or 'general'.\n\n"

        "Use 'network' for questions about networking, firewalls, "
        "DNS, VPNs, TCP/IP, OSI model, and network security.\n"

        "Use 'owasp' for questions about vulnerabilities, "
        "SQL injection, XSS, authentication, authorization, "
        "API security, and web application security.\n"

        "Use 'incident' for questions about incident response, "
        "malware incidents, phishing attacks, security breaches, "
        "SOC operations, and threat detection.\n"

        "Use 'general' for greetings, casual talk, or anything "
        "not related to these cybersecurity topics.\n\n"

        f"Query: {last_message}\n\n"

        "Return only one word: network, owasp, incident, or general."
    )

    response = llm.invoke(prompt)
    category = response.content.strip().lower()

    if "network" in category:
        category = "network"
    elif "owasp" in category:
        category = "owasp"
    elif "incident" in category:
        category = "incident"
    else:
        category = "general"

    return {"query_type" : category}


# SECOND NODE

def network_rag_node(state : State)->dict:
    """RETRIEVES VALUABLE INFORMATION FROM THE CSIT_III-II_CRYPTOGRAPHY AND NETWORK SECURITY DIGITAL NOTES (1) PDF"""

    query = state['messages'][-1].content
    docs = network_retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])

    return {'retrieved_context': context}

# THIRD NODE

def owasp_rag_node(state : State)->dict:
    """retrieves the valuable information from the OWASP_Testing_Guide_v4 pdf"""

    query = state['messages'][-1].content
    docs = owasp_retriever.invoke(query)
    context = "\n\n".join(doc.page_content for doc in docs)

    return {'retrieved_context':context}

# FOURTH NODE

def incident_rag_node(state : State)->dict:

    """retrieves the valuable information from the Federal_Government_Cybersecurity_Incident_and_Vulnerability_Response_Playbooks_508 pdf"""
    
    query = state['messages'][-1].content
    docs = incident_retriever.invoke(query)
    context = "\n\n".join(doc.page_content for doc in docs)

    return {'retrieved_context':context}


# FIFTH NODE 

def general_node(state : State)->dict:
    """answers the query on llm's general knowledge, No retrievel required"""

    return {'retrieved_context': 'NO_RETRIEVAL_NEEDED'}


# TILL NOW THE NODES WERE USED FOR TELLING THE STATE IF THE RETRIEVED CONTEXT IS GETTING OR NO
# NO RESPONSE WAS BEING GENERATED SO NOW THE LAST AND FINAL NODE WILL BE FOR GENERATION

#----------------------------- RESPONSE   NODE  -----------------------------------------------

def response_node(state : State)->dict:
    """Generates the final cybersecurity response"""

    query = state['messages'][-1].content
    context = state['retrieved_context']

    if context == "NO_RETRIEVAL_NEEDED":

        prompt = (
            "You are CyberSage, a friendly cybersecurity assistant. "
            "Answer the following question using your general knowledge. "
            "Keep the answer clear and beginner-friendly.\n\n"
            f"Question: \n\n{query}"
        )
    
    else:
         
        prompt = (
            "You are CyberSage, an AI cybersecurity knowledge assistant. "
            "Use the following retrieved context from cybersecurity "
            "documents to answer the question accurately.\n\n"

            "If the answer is not available in the provided context, "
            "clearly mention that the documents do not contain "
            "sufficient information. Do not invent facts.\n\n"

            f"Context:\n{context}\n\n"

            f"Question: {query}\n\n"

            "Give a clear, structured and beginner-friendly answer."
        )

    response = llm.invoke(prompt)
    
    return {'messages':[('ai',response.content.strip())]}

#  MAKING THE ROUTER FUNCTION NOW

def router_func(state:State):
    if state["query_type"] == 'network':
        return "network_rag"
    elif state["query_type"] == 'owasp':
        return "owasp_rag"
    elif state["query_type"] == "incident":
        return "incident_rag"
    else:
        return "general"
    
# BUILDING GRAPH

graph = StateGraph(State)

graph.add_node("classifier",classifier_node)
graph.add_node("network_rag",network_rag_node)
graph.add_node("owasp_rag",owasp_rag_node)
graph.add_node("incident_rag",incident_rag_node)
graph.add_node("general",general_node)
graph.add_node("response",response_node)

# creating edges

graph.add_edge(START,"classifier")
graph.add_conditional_edges("classifier",router_func)

graph.add_edge("network_rag",'response')
graph.add_edge("owasp_rag",'response')
graph.add_edge("incident_rag",'response')
graph.add_edge("general",'response')

graph.add_edge("response",END)


@st.cache_resource(show_spinner=False)
def load_app():
    return graph.compile()


# ===========================================================================
#                                   UI
# ===========================================================================

# ---------------------------------------------------------------------------
# Presentation data
# ---------------------------------------------------------------------------
ROUTES = {
    "network": {
        "label": "Network Security",
        "source": "Cryptography and Network Security notes",
        "blurb": "Firewalls, DNS, VPNs, TCP/IP, the OSI model and cryptography.",
    },
    "owasp": {
        "label": "Web Application Security",
        "source": "OWASP Testing Guide v4",
        "blurb": "Injection, XSS, authentication, authorization and API testing.",
    },
    "incident": {
        "label": "Incident Response",
        "source": "Federal Incident and Vulnerability Response Playbooks",
        "blurb": "Breaches, phishing, malware incidents and SOC procedures.",
    },
    "general": {
        "label": "General Knowledge",
        "source": "Model knowledge, no document retrieval",
        "blurb": "Greetings and anything outside the three document sets.",
    },
}

SUGGESTIONS = [
    ("network", "How does a stateful firewall differ from a packet-filtering firewall?"),
    ("owasp", "How do I test an application for SQL injection?"),
    ("incident", "What are the steps to respond to a phishing incident?"),
]

if "history" not in st.session_state:
    st.session_state.history = []
if "pending" not in st.session_state:
    st.session_state.pending = None

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-mark">
            <div class="brand-glyph">
                <svg viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M12 3l8 3v6c0 4.5-3.2 8.2-8 9-4.8-.8-8-4.5-8-9V6l8-3z"/>
                    <path d="M9 12l2 2 4-4"/>
                </svg>
            </div>
            <div class="brand-name">CyberSage</div>
        </div>
        <div class="brand-tag">A cybersecurity assistant that answers from your own reference documents.</div>
        <div class="side-title">Knowledge base</div>
        """,
        unsafe_allow_html=True,
    )
    for key in ("network", "owasp", "incident"):
        r = ROUTES[key]
        st.markdown(
            f'<div class="src"><b>{r["label"]}</b><span>{r["source"]}</span></div>',
            unsafe_allow_html=True,
        )
    r = ROUTES["general"]
    st.markdown(
        f'<div class="src muted"><b>{r["label"]}</b><span>{r["source"]}</span></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-title">Session</div>', unsafe_allow_html=True)
    if st.button("Clear conversation"):
        st.session_state.history = []
        st.session_state.pending = None
        st.rerun()

# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def render_trace(route: str):
    info = ROUTES.get(route, ROUTES["general"])
    retr = {
        "network": "network_rag",
        "owasp": "owasp_rag",
        "incident": "incident_rag",
        "general": "general",
    }[route]
    st.markdown(
        f"""
        <div class="trace">
            <span class="node">classifier</span><span class="join"></span>
            <span class="node hot">{retr}</span><span class="join"></span>
            <span class="node">response</span>
            <span class="src-name">{info['label']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_entry(entry: dict):
    if entry["role"] == "user":
        with st.chat_message("user"):
            st.markdown(
                f'<div class="user-wrap"><div class="who">You</div>'
                f'<div class="user-bubble">{entry["content"]}</div></div>',
                unsafe_allow_html=True,
            )
    else:
        with st.chat_message("assistant"):
            st.markdown('<div class="who">CyberSage</div>', unsafe_allow_html=True)
            render_trace(entry["route"])
            with st.container(border=False):
                st.markdown(entry["content"])
            ctx = entry.get("context", "")
            if ctx and ctx != "NO_RETRIEVAL_NEEDED":
                with st.expander("Retrieved passages used for this answer"):
                    safe = ctx.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                    st.markdown(f'<div class="ctx">{safe}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
if not st.session_state.history:
    st.markdown(
        """
        <div class="hero">
            <h1>Ask a security question. Get an answer grounded in your documents.</h1>
            <p>Each question is classified, sent to the matching reference document,
            and answered only from the passages retrieved. If the documents do not
            cover it, CyberSage says so.</p>
        </div>
        <div class="route-grid">
        """
        + "".join(
            f'<div class="route-card"><h4>{ROUTES[k]["label"]}</h4>'
            f'<p>{ROUTES[k]["blurb"]}</p><code>{k}</code></div>'
            for k in ("network", "owasp", "incident")
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="ask-title">Try one of these</div>', unsafe_allow_html=True)
    cols = st.columns(3)
    for col, (_, text) in zip(cols, SUGGESTIONS):
        with col:
            if st.button(text, key=f"sugg_{text}"):
                st.session_state.pending = text
                st.rerun()
else:
    st.markdown(
        '<div class="topbar"><h2>Conversation</h2>'
        f'<span>{len([h for h in st.session_state.history if h["role"] == "user"])} questions asked</span></div>',
        unsafe_allow_html=True,
    )
    for entry in st.session_state.history:
        render_entry(entry)

# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------
typed = st.chat_input("Ask about networks, web application security, or incident response")
question = typed or st.session_state.pending
st.session_state.pending = None

if question:
    user_entry = {"role": "user", "content": question}
    st.session_state.history.append(user_entry)
    render_entry(user_entry)

    try:
        app = load_app()
        with st.spinner("Classifying, retrieving and writing the answer"):
            result = app.invoke({"messages": [("human", question)]})
        answer = result["messages"][-1].content
        entry = {
            "role": "assistant",
            "content": answer,
            "route": result.get("query_type", "general"),
            "context": result.get("retrieved_context", ""),
        }
        st.session_state.history.append(entry)
        render_entry(entry)
    except Exception as exc:
        st.session_state.history.pop()
        st.error(
            "The assistant could not run. Check that your script loads without errors, "
            f"that your GROQ_API_KEY is set, and that the PDF paths exist.\n\nDetails: {exc}"
        )
