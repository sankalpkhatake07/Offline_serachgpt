from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
import ollama


def ask_pdf(question):

    # Load embedding model
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    # Load vector database
    vectorstore = Chroma(
        persist_directory="chroma_db",
        embedding_function=embeddings
    )

    use_pdf = False
    context = ""

    # Detect summary questions
    summary_keywords = [
        "summarize",
        "summary",
        "explain pdf",
        "about pdf",
        "document"
    ]

    # =========================
    # SUMMARY MODE
    # =========================
    if any(word in question.lower() for word in summary_keywords):

        data = vectorstore.get()

        documents = data["documents"]

        # Take first 10 chunks
        context = "\n".join(documents[:10])

        if len(context.strip()) > 0:
            use_pdf = True

    else:

        # =========================
        # NORMAL RAG SEARCH
        # =========================
        results = vectorstore.similarity_search_with_score(
            question,
            k=3
        )

        for doc, score in results:

            # Lower score = better match
            if score < 0.4:
                use_pdf = True
                context += doc.page_content + "\n"

    # =========================
    # SYSTEM PROMPT
    # =========================
    system_prompt = """
You are a smart AI assistant.

IMPORTANT RULES:
- Give direct answers only
- Maximum 2 sentences
- Do not generate stories
- Do not generate games
- Do not create scenarios
- Do not explain your reasoning
- Use PDF context only if relevant
- Ignore unrelated PDF content
- Never continue beyond the answer
"""

    # =========================
    # USER PROMPT
    # =========================
    if use_pdf:

        user_prompt = f"""
User Question:
{question}

PDF Context:
{context}

Answer ONLY using the PDF information.
"""

    else:

        user_prompt = f"""
User Question:
{question}

Answer normally using your own knowledge.
"""

    # =========================
    # AI RESPONSE
    # =========================
    response = ollama.chat(
        model="phi",
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        options={
            "temperature": 0.2,
            "num_predict": 100
        }
    )

    return response["message"]["content"]