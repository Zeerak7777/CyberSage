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

load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name ="sentence-transformers/all-MiniLM-L6-v2")

#                           MAKING THE RETRIEVER

def build_retriever(pdf_path:str):
    loader = PyPDFLoader(pdf_path)
    document = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size = 800, chunk_overlap = 100)
    chunks = splitter.split_documents(document)

    vectorstore = FAISS.from_documents(chunks,embeddings)

    return vectorstore.as_retriever(search_kwargs = {'k':4})

network_retriever = build_retriever("'/Users/zeerakkhan/Desktop/Langraph/CSIT_III-II_CRYPTOGRAPHY AND NETWORK SECURITY DIGITAL NOTES (1).pdf'")
owasp_retriever = build_retriever("/Users/zeerakkhan/Desktop/Langraph/OWASP_Testing_Guide_v4.pdf")
incident_retriever = build_retriever("/Users/zeerakkhan/Desktop/Langraph/Federal_Government_Cybersecurity_Incident_and_Vulnerability_Response_Playbooks_508C.pdf")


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

graph.add_edge(START,classifier_node)
graph.add_conditional_edges("classifier",router_func)

graph.add_edge("network_rag",'response')
graph.add_edge("owasp_rag",'response')
graph.add_edge("incident_rag",'response')

graph.add_edge("response",END)
    