import hashlib
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import Client, traceable

from config import (
    EMBEDDING_MODEL,
    LANGSMITH_API_KEY,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_MODEL,
    configure_langsmith,
    require_env,
)
from qa_pairs import QA_PAIRS


require_env()
configure_langsmith()


PROMPT_V1_NAME = "day22-rag-prompt-v1"
PROMPT_V2_NAME = "day22-rag-prompt-v2"


SYSTEM_V1 = (
    "You are a helpful AI assistant. Answer the user's question using ONLY the provided context. "
    "Keep your answer concise, usually 2 to 4 sentences. "
    "If the context does not contain the answer, say: I don't have enough information.\n\n"
    "Context:\n{context}"
)

SYSTEM_V2 = (
    "You are an expert AI tutor. Answer using ONLY the provided context.\n\n"
    "Instructions:\n"
    "1. Identify the key facts relevant to the question.\n"
    "2. Explain the answer clearly in 3 to 5 sentences.\n"
    "3. Prefer precise definitions and relationships between concepts.\n"
    "4. If the context is insufficient, say that the context does not contain enough information.\n\n"
    "Context:\n{context}"
)

PROMPT_V1 = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_V1),
        ("human", "{question}"),
    ]
)

PROMPT_V2 = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_V2),
        ("human", "{question}"),
    ]
)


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


def push_prompts_to_hub(client: Client) -> None:
    try:
        url = client.push_prompt(
            PROMPT_V1_NAME,
            object=PROMPT_V1,
            description="Day 22 RAG prompt V1: concise answers",
        )
        print(f"Pushed V1 to Prompt Hub: {url}")
    except Exception as exc:
        print(f"V1 push skipped or failed: {exc}")

    try:
        url = client.push_prompt(
            PROMPT_V2_NAME,
            object=PROMPT_V2,
            description="Day 22 RAG prompt V2: structured tutor answers",
        )
        print(f"Pushed V2 to Prompt Hub: {url}")
    except Exception as exc:
        print(f"V2 push skipped or failed: {exc}")


def pull_prompts_from_hub(client: Client) -> dict:
    prompts = {}

    try:
        prompts[PROMPT_V1_NAME] = client.pull_prompt(PROMPT_V1_NAME)
        print(f"Pulled {PROMPT_V1_NAME} from Prompt Hub")
    except Exception as exc:
        print(f"Using local fallback for V1: {exc}")
        prompts[PROMPT_V1_NAME] = PROMPT_V1

    try:
        prompts[PROMPT_V2_NAME] = client.pull_prompt(PROMPT_V2_NAME)
        print(f"Pulled {PROMPT_V2_NAME} from Prompt Hub")
    except Exception as exc:
        print(f"Using local fallback for V2: {exc}")
        prompts[PROMPT_V2_NAME] = PROMPT_V2

    return prompts


def get_prompt_version(request_id: str) -> str:
    hash_int = int(hashlib.md5(request_id.encode()).hexdigest(), 16)
    if hash_int % 2 == 0:
        return PROMPT_V1_NAME
    return PROMPT_V2_NAME


@traceable(name="ab-rag-query", tags=["ab-test", "step2"])
def ask_ab(retriever, prompt, question: str, version: str) -> dict:
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)

    answer = (prompt | llm | StrOutputParser()).invoke(
        {
            "context": context,
            "question": question,
        }
    )

    return {
        "question": question,
        "answer": answer,
        "version": version,
        "context": context,
    }


def main():
    print("=" * 60)
    print("Step 2: Prompt Hub A/B Routing")
    print("=" * 60)

    client = Client(api_key=LANGSMITH_API_KEY)

    push_prompts_to_hub(client)
    prompts = pull_prompts_from_hub(client)

    vectorstore = build_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    counts = {"v1": 0, "v2": 0}

    for i, qa in enumerate(QA_PAIRS, 1):
        question = qa["question"]
        request_id = f"req-{i:04d}"

        prompt_key = get_prompt_version(request_id)
        version = "v1" if prompt_key == PROMPT_V1_NAME else "v2"
        prompt = prompts[prompt_key]

        result = ask_ab(retriever, prompt, question, version)
        counts[version] += 1

        print(f"[{i:02d}/50] [prompt-{version}] {question}")
        print(f"A: {result['answer'][:250]}")
        print()

    print("Routing summary:")
    print(f"prompt-v1: {counts['v1']}")
    print(f"prompt-v2: {counts['v2']}")
    print("Open LangSmith to verify 50 additional ab-rag-query traces.")


if __name__ == "__main__":
    main()
