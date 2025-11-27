import os
from dotenv import load_dotenv
import gradio as gr

# Load env
load_dotenv()

# ---------------------------
# OpenAI + LangChain Imports
# ---------------------------
from openai import OpenAI
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ---------------------------
# Initialize Client
# ---------------------------
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ---------------------------
# Data Loading + RAG Setup
# ---------------------------
DATA_FILE_PATH = "eleven_madison_park_data.txt"

loader = TextLoader(DATA_FILE_PATH, encoding="utf8")
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
documents = text_splitter.split_documents(docs)

embeddings = OpenAIEmbeddings()
vectordb = Chroma.from_documents(documents, embedding=embeddings)

retriever = vectordb.as_retriever(search_kwargs={"k": 3})

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant. Use ONLY the following context to answer the question.

<context>
{context}
</context>

Question: {question}

Answer:
""")

retrieve_with_sources = RunnableParallel(
    {
        "question": RunnablePassthrough(),
        "docs": retriever,
    }
)

def join_docs(inputs):
    docs = inputs["docs"]
    context = "\n\n".join(d.page_content for d in docs)
    return {
        "question": inputs["question"],
        "context": context,
        "source_documents": docs
    }

answer_chain = prompt | llm | StrOutputParser()

def build_final_output(inputs):
    answer = answer_chain.invoke(
        {"context": inputs["context"], "question": inputs["question"]}
    )
    return {
        "answer": answer,
        "source_documents": inputs["source_documents"],
    }

retrieval_chain = retrieve_with_sources | join_docs | build_final_output

# ---------------------------
# Helper Function for Gradio
# ---------------------------
def ask_elevenmadison_assistant(user_query: str):
    if not user_query.strip():
        return "Please enter a valid question.", ""

    try:
        result = retrieval_chain.invoke(user_query)

        answer = result["answer"]
        sources_list = result["source_documents"]

        formatted_sources = []
        for i, doc in enumerate(sources_list, 1):
            snippet = doc.page_content[:300].strip().replace("\n", " ")
            formatted_sources.append(
                f"### Source {i}\n"
                f"**Snippet:** {snippet}...\n\n"
                f"**Metadata:** {doc.metadata}\n"
            )

        sources_text = "\n---\n".join(formatted_sources)

        return answer, sources_text

    except Exception as e:
        return f"Error: {str(e)}", ""


# ---------------------------
# Gradio UI
# ---------------------------
def create_ui():
    with gr.Blocks(theme=gr.themes.Soft(), title="Eleven Madison Park Q&A Assistant") as demo:
        # Add top margin
        gr.HTML("""
        <style>
            .gradio-container {
                padding-top: 40px !important;
            }
        </style>
        """)

        gr.HTML("""
        <div style="text-align: center; margin-bottom: 25px;">
            <h1 style="font-size: 32px; margin-bottom: 10px;">
                🍽️ Eleven Madison Park — AI Q&A Assistant
            </h1>
            <p style="font-size: 17px; color: #555; margin: 0;">
                Ask anything about Eleven Madison Park (menu, cuisine, chef, dining style, reviews, etc).
            </p>
            <p style="font-size: 15px; color: #666; margin-top: 8px;">
                This AI uses <b>RAG</b> (retrieval augmented generation) with context from the provided text file.
            </p>
        </div>
        """)

        question = gr.Textbox(
            label="Enter your question",
            placeholder="Type your question here...",
            lines=2
        )

        answer = gr.Markdown(label="AI Answer")
        sources = gr.Markdown(label="Retrieved Sources")

        with gr.Row():
            submit = gr.Button("Ask", variant="primary")
            clear = gr.Button("Clear")

        submit.click(
            fn=ask_elevenmadison_assistant,
            inputs=question,
            outputs=[answer, sources]
        )

        clear.click(lambda: ("", ""), outputs=[answer, sources])

        gr.Examples(
            examples=[
                "What type of cuisine does Eleven Madison Park serve?",
                "Who is the head chef?",
                "Is it a plant-based restaurant?",
                "What is the dining experience like?",
                "What awards has it won?"
            ],
            inputs=question
        )

        # FOOTER — added here
        gr.HTML("""
        <style>
        .footer-neon {
            width: 100%;
            margin-top: 50px;
            padding: 22px 0;
            background: linear-gradient(90deg, #0a0a0a, #111, #0a0a0a);
            border-top: 1px solid #333;
            text-align: center;
            color: #e0e0e0;
            font-size: 15px;
            position: relative;
        }
        .footer-neon b {
            color: #6bbcff;
            text-shadow: 0 0 8px #4aa3ff, 0 0 14px #4aa3ff;
        }
        .footer-icons {
            margin-top: 8px;
        }
        .footer-icons a {
            margin: 0 10px;
            display: inline-block;
            opacity: 0.85;
            transition: 0.2s ease;
        }
        .footer-icons a:hover {
            opacity: 1;
            transform: scale(1.12);
        }
        .footer-icons svg {
            width: 22px;
            height: 22px;
            fill: #6bbcff;
            filter: drop-shadow(0 0 4px #4aa3ff);
        }
        .footer-disclaimer {
            margin-top: 6px;
            color: #999;
            font-size: 12px;
            font-style: italic;
        }
        </style>

        <div class="footer-neon">
            Developed by <b>Alhad</b> — just for fun 😄

            <div class="footer-icons">
                <a href="https://github.com/" target="_blank" title="GitHub">
                    <svg viewBox="0 0 16 16">
                        <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 
                        2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 
                        0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 
                        1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 
                        0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 
                        0 0 .67-.21 2.2.82.64-.18 1.32-.27 
                        2-.27s1.36.09 2 .27c1.53-1.04 
                        2.2-.82 2.2-.82.44 1.1.16 1.92.08 
                        2.12.51.56.82 1.27.82 2.15 
                        0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 
                        1.48 0 1.07-.01 1.93-.01 2.2 
                        0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"/>
                    </svg>
                </a>

                <a href="https://www.linkedin.com/in/alhadb/" target="_blank" title="LinkedIn">
                    <svg viewBox="0 0 24 24">
                        <path d="M4.98 3.5C4.98 4.88 3.86 6 2.5 
                        6S0 4.88 0 3.5 1.12 1 2.5 1s2.48 1.12 
                        2.48 2.5zM.5 8h4V24h-4V8zm7.5 
                        0h3.8v2.16h.05c.53-1 1.84-2.16 
                        3.79-2.16C21.44 8 24 10.46 24 15.08V24h-4v-8.08c0-1.92-.03-4.39-2.67-4.39-2.67 
                        0-3.08 2.08-3.08 4.23V24h-4V8z"/>
                    </svg>
                </a>
            </div>

            <div class="footer-disclaimer">
                No legal implications — just a personal hobby project.
            </div>
        </div>
        """)
    return demo


demo = create_ui()

# Run app
demo.launch()
