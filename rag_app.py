import os
import sys
import threading
import uuid
from dotenv import load_dotenv

import tkinter as tk
from tkinter.scrolledtext import ScrolledText

import ttkbootstrap as ttk
from ttkbootstrap.constants import *

from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model

# =========================================
# 0. BASE DIRECTORY (works for .py + .bat)
# =========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PERSIST_DIR = os.path.join(BASE_DIR, "chroma_demo")

# Load .env located next to this script
load_dotenv(os.path.join(BASE_DIR, ".env"))

openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise RuntimeError("OPENAI_API_KEY missing in .env next to rag_chat_tk.py")


# =========================================
# 1. LangGraph RAG BACKEND
# =========================================

class RAGState(MessagesState):
    context: str  # RAG context


def concat_docs(docs) -> str:
    return "\n\n---\n\n".join(d.page_content for d in docs)


# Embeddings + VectorDB
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectordb = Chroma(
    collection_name="demo",
    embedding_function=embeddings,
    persist_directory=PERSIST_DIR,
)

retriever = vectordb.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 8, "fetch_k": 40, "lambda_mult": 0.5},
)

# LLM
llm = init_chat_model(
    model="gpt-4o-mini",
    temperature=0,
    model_provider="openai",
)

# Prompt with history + context
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a business analyst and helpful assistant. "
        "Answer questions as accurate and diligent as possible. "
        "Do not speculate or invent facts; rely only on the provided context. "
        "If context is insufficient, say you don't know."
    ),
    MessagesPlaceholder(variable_name="history", n_messages=20),
    (
        "system",
        "Context (may be empty). Use it if useful:\n{context}"
    ),
    MessagesPlaceholder(variable_name="question", n_messages=1),
])

chain = prompt | llm


# Nodes -------------------------------------------------

def retriever_node(state: RAGState):
    msgs = state.get("messages", [])
    if not msgs:
        return {"context": ""}
    query = msgs[-1].content
    docs = retriever.invoke(query)
    context = concat_docs(docs)
    return {"context": context}


def chat_node(state: RAGState):
    msgs = state.get("messages", [])
    history = msgs[:-1]
    question = msgs[-1:]
    context = state.get("context", "")
    ai = chain.invoke({"history": history, "question": question, "context": context})
    return {"messages": [ai]}


# Graph -------------------------------------------------

builder = StateGraph(RAGState)
builder.add_node("retriever_node", retriever_node)
builder.add_node("chat_node", chat_node)

builder.add_edge(START, "retriever_node")
builder.add_edge("retriever_node", "chat_node")
builder.add_edge("chat_node", END)

graph = builder.compile(checkpointer=MemorySaver())


# =========================================
# 2. TKINTER + ttkbootstrap FRONTEND
# =========================================

class RAGChatGUI:
    def __init__(self, root: ttk.Window):
        self.root = root
        self.root.title("RAG Chat (LangGraph + Tkinter)")
        self.root.geometry("900x600")

        # current thread_id for LangGraph MemorySaver
        self.thread_id = self._new_thread_id()

        # --- Top title bar ---
        top_frame = ttk.Frame(self.root, padding=10)
        top_frame.pack(fill=X)

        title_label = ttk.Label(
            top_frame,
            text="RAG Chat (LangGraph)",
            font=("Segoe UI", 16, "bold")
        )
        title_label.pack(side=LEFT)

        self.thread_label = ttk.Label(
            top_frame,
            text=f"Thread: {self.thread_id}",
            bootstyle="secondary"
        )
        self.thread_label.pack(side=RIGHT)

        # --- Chat Text Box ---
        chat_frame = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        chat_frame.pack(fill=BOTH, expand=True)

        self.chat_box = ScrolledText(
            chat_frame,
            wrap=tk.WORD,
            state="disabled",
            font=("Segoe UI", 11)
        )
        self.chat_box.pack(fill=tk.BOTH, expand=True)

        # --- Input + Buttons ---
        bottom_frame = ttk.Frame(self.root, padding=10)
        bottom_frame.pack(fill=X)

        self.entry = ttk.Entry(bottom_frame, font=("Segoe UI", 11))
        self.entry.pack(side=LEFT, fill=X, expand=True)
        self.entry.bind("<Return>", self.send_event)

        send_btn = ttk.Button(
            bottom_frame,
            text="Send",
            bootstyle="success",
            command=self.send_click
        )
        send_btn.pack(side=LEFT, padx=(8, 0))

        new_chat_btn = ttk.Button(
            bottom_frame,
            text="New Chat",
            bootstyle="secondary-outline",
            command=self.new_chat
        )
        new_chat_btn.pack(side=LEFT, padx=(8, 0))

        self.append("System", "RAG-Chat ready. Ask your question.\n")

    # ---------- Helper methods ----------

    def _new_thread_id(self) -> str:
        return f"tk-chat-{uuid.uuid4().hex[:8]}"

    def _current_config(self):
        return {"configurable": {"thread_id": self.thread_id}}

    def append(self, speaker: str, text: str):
        self.chat_box.config(state="normal")
        self.chat_box.insert(tk.END, f"{speaker}: {text}\n\n")
        self.chat_box.config(state="disabled")
        self.chat_box.see(tk.END)

    # ---------- Events ----------

    def send_event(self, event):
        self.send_click()

    def send_click(self):
        content = self.entry.get().strip()
        if not content:
            return
        self.entry.delete(0, tk.END)
        self.append("You", content)
        self.entry.config(state="disabled")
        threading.Thread(target=self.run_graph, args=(content,), daemon=True).start()

    def run_graph(self, text: str):
        try:
            user_message = HumanMessage(content=text)
            result = graph.invoke(
                {"messages": [user_message]},
                self._current_config()
            )
            answer = result["messages"][-1].content
        except Exception as e:
            answer = f"[Error] {e}"

        self.root.after(0, lambda: self.finish(answer))

    def finish(self, text: str):
        self.append("Bot", text)
        self.entry.config(state="normal")
        self.entry.focus()

    def new_chat(self):
        # create new thread id => fresh conversation in MemorySaver
        self.thread_id = self._new_thread_id()
        self.thread_label.config(text=f"Thread: {self.thread_id}")

        # clear chat window and show new system msg
        self.chat_box.config(state="normal")
        self.chat_box.delete("1.0", tk.END)
        self.chat_box.config(state="disabled")
        self.append("System", "Started a new chat. Ask your question.\n")


def main():
    # ttkbootstrap themed window
    app = ttk.Window(themename="flatly")  # try "superhero", "cyborg", etc. if you like
    gui = RAGChatGUI(app)
    app.mainloop()


if __name__ == "__main__":
    main()
