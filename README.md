Live demo: https://cybersage-cncmutqed7gmmqyltbjycm.streamlit.app
A cybersecurity question-answering assistant built with LangGraph and retrieval-augmented generation (RAG). Each question is classified, routed to the matching reference document, and answered only from the passages retrieved. If the documents do not cover the question, CyberSage says so instead of inventing an answer.

How it works
Classify. An LLM sorts the question into one of four categories: network, owasp, incident, or general.
Retrieve. The question is sent to the matching FAISS index and the top 4 passages are returned. General questions skip retrieval.
Respond. The LLM writes a structured, beginner-friendly answer grounded in the retrieved context.
START -> classifier -> network_rag  -\
                    -> owasp_rag    --> response -> END
                    -> incident_rag -/
                    -> general ----/
Knowledge base
Route	Source document
network	Cryptography and Network Security digital notes
owasp	OWASP Testing Guide v4
incident	Federal Government Cybersecurity Incident and Vulnerability Response Playbooks
general	Model knowledge, no retrieval
Tech stack
LangGraph for the routing workflow
Groq (openai/gpt-oss-120b) as the LLM
Hugging Face all-MiniLM-L6-v2 for embeddings
FAISS for vector search
PyPDF and LangChain text splitters for document loading and chunking
Streamlit for the interface
Interface

The chat interface shows which path each question took through the graph (classifier, retriever, response) and lets you expand the exact passages used to build each answer.

Project structure
app.py              Backend graph and Streamlit interface
requirements.txt    Python dependencies
docs/               The three PDF reference documents
Run locally
Clone the repository and install the dependencies:
pip install -r requirements.txt
Create a .env file in the project root:
GROQ_API_KEY=your_key_here
Make sure the three PDFs are inside the docs/ folder.
Start the app:
streamlit run app.py

The first launch takes a minute while the embedding model downloads and the PDFs are indexed.

Deploy

The app runs on Streamlit Community Cloud or Hugging Face Spaces. Add GROQ_API_KEY in the platform's secrets settings. Do not commit your .env file.

Limitations
Answers are limited to what the three documents contain.
The classifier relies on the LLM, so unusual phrasing can occasionally route a question to the wrong document.
Each question is handled independently; the assistant does not use earlier messages as context.
