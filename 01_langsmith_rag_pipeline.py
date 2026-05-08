from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable

from config import (
    EMBEDDING_MODEL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_MODEL,
    configure_langsmith,
    require_env,
)
from qa_pairs import QA_PAIRS


require_env()
configure_langsmith()


llm = ChatOpenAI(
    model=OPENAI_MODEL,
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL,
    temperature=0,
)

embeddings = OpenAIEmbeddings(
    model=EMBEDDING_MODEL,
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL,
)


RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant. Answer using ONLY the provided context. "
            "If the context does not contain the answer, say you do not have enough information.\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


def build_vectorstore():
    text = Path("data/knowledge_base.txt").read_text(encoding="utf-8")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = splitter.split_text(text)

    print(f"Loaded knowledge base")
    print(f"Split into {len(chunks)} chunks")

    return FAISS.from_texts(chunks, embeddings)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )

    return chain


@traceable(name="rag-query", tags=["rag", "step1"])
def ask(chain, question: str) -> str:
    return chain.invoke(question)


def main():
    print("=" * 60)
    print("Step 1: LangSmith RAG Pipeline")
    print("=" * 60)

    vectorstore = build_vectorstore()
    chain = build_rag_chain(vectorstore)

    questions = [item["question"] for item in QA_PAIRS]

    for i, question in enumerate(questions, 1):
        answer = ask(chain, question)
        print(f"[{i:02d}/{len(questions)}] Q: {question}")
        print(f"A: {answer[:300]}")
        print()

    print(f"Sent {len(questions)} traces to LangSmith.")
    print("Open https://smith.langchain.com to verify traces.")


if __name__ == "__main__":
    main()
