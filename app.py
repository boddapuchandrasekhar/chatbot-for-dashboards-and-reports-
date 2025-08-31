# app.py
import os
from pathlib import Path
from typing import List, Optional

import gradio as gr

# LangChain imports
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.schema import Document
from langchain_groq import ChatGroq

# -----------------------
# Config
# -----------------------
PERSIST_BASE = "/data" if os.path.exists("/data") else "."
CHROMA_DIR = os.path.join(PERSIST_BASE, "chroma_db")
os.makedirs(CHROMA_DIR, exist_ok=True)

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# instantiate embedding & splitter
embedding = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

# -----------------------
# Vectorstore
# -----------------------
vectordb: Optional[Chroma] = None

def try_load_persisted():
    global vectordb
    try:
        if any(Path(CHROMA_DIR).iterdir()):
            vectordb = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedding)
            return "✅ Loaded existing vector DB."
    except Exception as e:
        print("Could not load persisted chroma:", e)
    return None

def ingest_texts_from_repo(all_text_path: str = "all_text.txt"):
    global vectordb
    if Path(all_text_path).exists():
        loader = TextLoader(all_text_path, encoding="utf-8")
        docs = loader.load()
        splits = text_splitter.split_documents(docs)
        vectordb = Chroma.from_documents(documents=splits, embedding=embedding, persist_directory=CHROMA_DIR)
        return f"📂 Ingested {len(splits)} chunks from {all_text_path}."
    return "⚠️ No 'all_text.txt' found in repo."

# startup
_startup_msg = try_load_persisted() or ingest_texts_from_repo()

# -----------------------
# LLM (Groq)
# -----------------------
GROQ_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_KEY:
    print("⚠️ GROQ_API_KEY missing. Add it in Space Settings -> Secrets.")

llm = ChatGroq(groq_api_key=GROQ_KEY, model_name="llama-3.1-8b-instant") if GROQ_KEY else None


# -----------------------
# Ingest uploaded files (optional)
# -----------------------
def ingest_uploaded_texts(files):
    global vectordb
    if not files:
        return "⚠️ No files uploaded."

    docs = []
    for f in files:
        try:
            with open(f.name, "r", encoding="utf-8") as fh:
                txt = fh.read()
        except Exception:
            with open(f.name, "rb") as fh:
                txt = fh.read().decode("utf-8", errors="ignore")
        docs.append(Document(page_content=txt))

    splits = text_splitter.split_documents(docs)
    if vectordb is None:
        vectordb = Chroma.from_documents(documents=splits, embedding=embedding, persist_directory=CHROMA_DIR)
    else:
        vectordb.add_documents(splits)

    return f"✅ Ingested {len(splits)} chunks. Stored in {CHROMA_DIR}."

# -----------------------
# Answer queries
# -----------------------
def format_docs(docs: List[Document]):
    return "\n\n---\n\n".join(d.page_content for d in docs)

def answer_query(question: str, top_k: int = 4):
    if vectordb is None:
        return "⚠️ Knowledge base not ready."

    retriever = vectordb.as_retriever(search_kwargs={"k": top_k})
    docs = retriever.invoke(question)  # updated API (invoke instead of get_relevant_documents)
    context = format_docs(docs) if docs else None

    prompt = f"""You are an assistant for Dashboard & Reports questions.
Use the CONTEXT below if relevant. If the answer cannot be found in the context, answer concisely using general knowledge.

CONTEXT:
{context or 'No relevant context found.'}

QUESTION:
{question}

Answer concisely and reference context when appropriate."""

    if not llm:
        return context or "⚠️ LLM not initialized (GROQ_API_KEY missing)."

    try:
        resp = llm.invoke(prompt)
        return getattr(resp, "content", str(resp))
    except Exception as e:
        return f"❌ LLM invocation error: {e}"

# -----------------------
# Gradio UI
# -----------------------
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 📈 Dashboard & Reports Chatbot")

    chat = gr.Chatbot(type="messages", height=480)
    txt = gr.Textbox(placeholder="Type your question...", show_label=False)
    ask_btn = gr.Button("Ask 🔍")
    clear_btn = gr.Button("Clear 🧹")

    def submit_fn(user_input, history):
        history = history or []
        ans = answer_query(user_input)
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": ans})
        return history, ""

    ask_btn.click(submit_fn, [txt, chat], [chat, txt])
    txt.submit(submit_fn, [txt, chat], [chat, txt])
    clear_btn.click(lambda: [], None, chat, queue=False)

if __name__ == "__main__":
    # ⚡ No share=True (Spaces gives live link automatically)
    demo.launch(server_name="0.0.0.0", server_port=7860)
