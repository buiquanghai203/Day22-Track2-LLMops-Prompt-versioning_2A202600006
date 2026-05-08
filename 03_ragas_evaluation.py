import json
import warnings
from pathlib import Path

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from config import (
    EMBEDDING_MODEL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_MODEL,
    configure_langsmith,
    require_env,
)
from qa_pairs import QA_PAIRS

warnings.filterwarnings("ignore")

require_env()
configure_langsmith()


SYSTEM_V1 = (
    "You are a strictly grounded RAG assistant. Answer using ONLY facts explicitly stated in the context. "
    "Do not add background knowledge, examples, or assumptions. "
    "Use 1 to 2 concise sentences. "
    "If the context does not explicitly contain the answer, say: I don't have enough information.\n\n"
    "Context:\n{context}"
)

SYSTEM_V2 = (
    "You are a strictly grounded AI tutor. Answer using ONLY facts explicitly stated in the context.\n\n"
    "Instructions:\n"
    "1. Select only the facts from the context that directly answer the question.\n"
    "2. Write 2 to 3 short sentences.\n"
    "3. Do not include facts that are not present in the context.\n"
    "4. If the context is insufficient, say: I don't have enough information.\n\n"
    "Context:\n{context}"
)

PROMPTS = {
    "v1": ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_V1),
            ("human", "{question}"),
        ]
    ),
    "v2": ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_V2),
            ("human", "{question}"),
        ]
    ),
}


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


def run_rag(retriever, prompt, question: str) -> dict:
    docs = retriever.invoke(question)
    contexts = [doc.page_content for doc in docs]
    context_text = "\n\n".join(contexts)

    answer = (prompt | llm | StrOutputParser()).invoke(
        {
            "context": context_text,
            "question": question,
        }
    )

    return {
        "answer": answer,
        "contexts": contexts,
    }


def collect_rag_outputs(vectorstore, prompt_version: str) -> list[dict]:
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    prompt = PROMPTS[prompt_version]

    results = []

    print()
    print(f"Running 50 questions with prompt {prompt_version}")

    for i, qa in enumerate(QA_PAIRS, 1):
        out = run_rag(retriever, prompt, qa["question"])

        results.append(
            {
                "question": qa["question"],
                "reference": qa["reference"],
                "answer": out["answer"],
                "contexts": out["contexts"],
            }
        )

        print(f"[{i:02d}/50] {qa['question']}")

    return results


def build_ragas_dataset(rag_results: list[dict]) -> EvaluationDataset:
    samples = [
        SingleTurnSample(
            user_input=item["question"],
            response=item["answer"],
            retrieved_contexts=item["contexts"],
            reference=item["reference"],
        )
        for item in rag_results
    ]

    return EvaluationDataset(samples=samples)


def average_metric(values) -> float:
    clean_values = []

    for value in values:
        if value is None:
            continue

        try:
            if np.isnan(value):
                continue
        except TypeError:
            pass

        clean_values.append(float(value))

    if not clean_values:
        return 0.0

    return float(np.mean(clean_values))


def run_ragas_eval(rag_results: list[dict], version: str) -> dict:
    print()
    print(f"Running RAGAS evaluation for prompt {version}")

    dataset = build_ragas_dataset(rag_results)

    result = evaluate(
        dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_recall,
            context_precision,
        ],
        llm=llm,
        embeddings=embeddings,
    )

    scores = {}

    for metric in [
        "faithfulness",
        "answer_relevancy",
        "context_recall",
        "context_precision",
    ]:
        scores[metric] = average_metric(result[metric])
        print(f"{metric:20s}: {scores[metric]:.4f}")

    return scores


def print_comparison(v1_scores: dict, v2_scores: dict) -> None:
    print()
    print("=" * 70)
    print("RAGAS Comparison")
    print("=" * 70)
    print(f"{'Metric':24s} {'V1':>10s} {'V2':>10s} {'Winner':>10s}")

    for metric in [
        "faithfulness",
        "answer_relevancy",
        "context_recall",
        "context_precision",
    ]:
        v1 = v1_scores[metric]
        v2 = v2_scores[metric]
        winner = "V1" if v1 > v2 else "V2"
        print(f"{metric:24s} {v1:10.4f} {v2:10.4f} {winner:>10s}")


def main():
    print("=" * 60)
    print("Step 3: RAGAS Evaluation")
    print("=" * 60)

    Path("data").mkdir(exist_ok=True)

    vectorstore = build_vectorstore()

    v1_results = collect_rag_outputs(vectorstore, "v1")
    v2_results = collect_rag_outputs(vectorstore, "v2")

    v1_scores = run_ragas_eval(v1_results, "v1")
    v2_scores = run_ragas_eval(v2_results, "v2")

    print_comparison(v1_scores, v2_scores)

    best_faithfulness = max(v1_scores["faithfulness"], v2_scores["faithfulness"])
    target_met = best_faithfulness >= 0.8

    if target_met:
        print(f"Target met: faithfulness = {best_faithfulness:.4f}")
    else:
        print(f"Below target: faithfulness = {best_faithfulness:.4f}")

    report = {
        "prompt_v1_scores": v1_scores,
        "prompt_v2_scores": v2_scores,
        "target_met": target_met,
    }

    report_path = Path("data/ragas_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved {report_path}")


if __name__ == "__main__":
    main()
