---
title: Eleven Madison RAG Assistant
emoji: 🍽️
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "4.19.2"
app_file: app.py
pinned: false
---

# 🍽️ Eleven Madison Park — RAG AI Assistant

An interactive **RAG-powered chatbot** that answers questions about **Eleven Madison Park** using a curated text dataset.  
Built with **Gradio**, **LangChain**, **Chroma**, and **OpenAI**.

This demo showcases Retrieval-Augmented Generation: the model retrieves relevant passages from the restaurant dataset before generating an answer.

---

## 🚀 Features

- 🔍 **RAG (Retrieval Augmented Generation)** pipeline  
- 📚 Context retrieved from a local text dataset  
- 🤖 OpenAI GPT-4o-mini model for high-quality answers  
- 💬 Clean Gradio interface  
- ✨ Cyberpunk-style neon footer (just for fun!)  

---

## 🧠 How It Works

1. The app loads a text file about **Eleven Madison Park**.  
2. LangChain splits the text into chunks and embeds them.  
3. Chroma stores and retrieves the chunks.  
4. When you ask a question:
   - Relevant text is retrieved (k=3)
   - The model answers **using ONLY retrieved context**
5. Sources are shown below each answer.

---

## ▶️ Usage

Just type a question into the input box, such as:

- *“What is Eleven Madison Park famous for?”*  
- *“Is it a plant-based restaurant?”*  
- *“Who is the head chef?”*  
- *“Describe the dining experience.”*

The assistant will respond using context from the dataset.

---

## 🛠️ Tech Stack

- **Gradio** (UI)
- **OpenAI GPT-4o-mini**
- **LangChain**
- **ChromaDB**
- **Python 3.10+**

---

## 🔑 Environment Variables

Add your OpenAI key inside  
**Settings → Secrets** in HuggingFace Spaces:

