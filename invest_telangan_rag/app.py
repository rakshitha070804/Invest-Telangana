
import os
import streamlit as st

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from retrieval import hybrid_search

load_dotenv()


# ==========================================
# 1. STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Invest Telangana RAG Assistant",
    page_icon="🏢",
    layout="wide"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

.title {
    text-align: center;
    color: #17365D;
    font-size: 35px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #555555;
    font-size: 18px;
}

.stChatMessage {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. APPLICATION HEADER
# ==========================================

st.markdown(
    '<div class="title">🏢 Invest Telangana Global Summit 2026</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Hybrid RAG Assistant</div>',
    unsafe_allow_html=True
)

st.write(
    "Ask questions about the Invest Telangana "
    "Global Summit 2026 report."
)

st.divider()


# ==========================================
# 4. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("⚙️ Settings")

    st.write("Hybrid RAG Assistant")

    st.write("**Retrieval Methods:**")
    st.write("✅ FAISS Semantic Search")
    st.write("✅ BM25 Keyword Search")
    st.write("✅ Reciprocal Rank Fusion")

    st.write("**LLM:** Gemini")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.messages = []
        st.rerun()

    st.caption("Invest Telangana Global Summit 2026")


# ==========================================
# 5. INITIALIZE GEMINI MODEL
# ==========================================

@st.cache_resource
def load_model():

    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError(
            "GOOGLE_API_KEY is missing. "
            "Please configure it in your .env file."
        )

    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0.2
    )


# ==========================================
# 6. EXTRACT GEMINI RESPONSE TEXT
# ==========================================

def extract_answer(response):

    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        text_parts = []

        for item in content:

            if isinstance(item, dict):

                if item.get("type") == "text":
                    text_parts.append(item.get("text", ""))

            elif isinstance(item, str):
                text_parts.append(item)

        return "\n".join(text_parts).strip()

    return str(content)


# ==========================================
# 7. INITIALIZE CHAT HISTORY
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# 8. DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):

            with st.expander("📚 View retrieved sources"):

                for source in message["sources"]:

                    st.markdown(
                        f"**{source['id']} – Page {source['page']}**"
                    )

                    st.write(source["content"])

                    st.divider()


# ==========================================
# 9. USER QUESTION INPUT
# ==========================================

question = st.chat_input("Ask your question here...")


if question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)


    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner("🔍 Searching the report and generating answer..."):

            try:

                # Step 1: Hybrid retrieval
                results = hybrid_search(question, top_k=5)

                if not results:
                    raise ValueError(
                        "No relevant documents were retrieved."
                    )


                # Step 2: Prepare documents and sources
                docs = [doc for doc, score in results]

                sources = []
                context_parts = []

                for i, doc in enumerate(docs, 1):

                    page = doc.metadata.get("page")

                    page_number = (
                        page + 1
                        if isinstance(page, int)
                        else "Unknown"
                    )

                    source_id = f"Source {i}"

                    source_name = doc.metadata.get(
                        "source",
                        "Invest Telangana Report"
                    )

                    sources.append({
                        "id": source_id,
                        "page": page_number,
                        "name": source_name,
                        "content": doc.page_content
                    })

                    context_parts.append(
                        f"""
[{source_id} | Page {page_number}]
{doc.page_content}
"""
                    )


                # Step 3: Prepare context
                context = "\n\n".join(context_parts)


                # Step 4: Prepare Gemini prompt
                prompt = f"""
You are an assistant for the
Invest Telangana Global Summit 2026.

Answer the user's question using only
the provided report context.

Instructions:

1. Give clear and simple answers.
2. Use bullet points when appropriate.
3. Do not invent facts, figures or statistics.
4. Cite supporting sources using their exact
   source ID and page number.
   Example: [Source 1, Page 1]
5. Do not create citations that are not present
   in the provided context.
6. If information is unavailable, say:
   "The information is not available in the
   provided report."

Report Context:

{context}

User Question:

{question}

Answer:
"""


                # Step 5: Generate answer
                llm = load_model()

                response = llm.invoke(prompt)

                answer = extract_answer(response)

                if not answer:
                    answer = (
                        "I could not generate an answer. "
                        "Please try another question."
                    )


                # Step 6: Display answer
                st.markdown(answer)


                # Step 7: Display retrieved sources
                with st.expander("📚 View retrieved sources"):

                    for source in sources:

                        st.markdown(
                            f"### {source['id']}"
                        )

                        st.write(
                            "**Document:**",
                            source["name"]
                        )

                        st.write(
                            "**Page:**",
                            source["page"]
                        )

                        st.write("**Retrieved content:**")

                        st.write(source["content"])

                        st.divider()


                # Step 8: Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })


            except Exception as e:

                answer = f"An error occurred: {str(e)}"

                st.error(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": []
                })
