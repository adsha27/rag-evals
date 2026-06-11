"""
Baseline RAG: direct query embedding (no HyDE or Self-RAG).
Use this as the comparison baseline when running evals.

Run:
  python examples/basic_rag.py --index   # build index from sample docs
  python examples/basic_rag.py           # interactive Q&A
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rag_evals.retriever import DenseRetriever, Document
from rag_evals import llm

# Government policy document chunks — representative of the production RAG use case
# (citizen queries about scheme eligibility rarely share vocabulary with policy text)
SAMPLE_DOCS = [
    Document(id="naps_eligibility", text="Under the National Apprenticeship Promotion Scheme (NAPS), any Indian citizen above the age of 14 years may enroll as an apprentice. Graduates, diploma holders, and ITI pass-outs are eligible. The apprentice must not be a full-time student at any educational institution during the apprenticeship period."),
    Document(id="naps_stipend", text="The Government of India reimburses 25% of the prescribed stipend subject to a maximum of Rs. 1500 per month per apprentice to the employer. The remaining stipend is paid by the establishment. Apprentices are not entitled to any other allowance, wage, or pay."),
    Document(id="naps_registration", text="Employers with 30 or more workers are mandated to engage apprentices under the Apprentices Act 1961. Registration of establishments and apprentices is done through the National Apprenticeship Training Scheme portal at apprenticeshipindia.org. OTP-based Aadhaar verification is required for apprentice registration."),
    Document(id="naps_duration", text="The duration of apprenticeship training ranges from 6 months to 3 years depending on the trade. For graduate and diploma apprentices, the training period is one year. ITI pass-outs serve a one-year apprenticeship. The contract of apprenticeship must be registered with the Apprenticeship Adviser."),
    Document(id="rte_eligibility", text="Under the Right to Education Act 2009, children between 6 and 14 years of age are entitled to free and compulsory education. Economically Weaker Section (EWS) children and children from Disadvantaged Groups (DG) are entitled to 25% reservation in private unaided schools under Section 12(1)(c)."),
    Document(id="rte_documents", text="Documents required for RTE admission: proof of age (birth certificate or Aadhaar), proof of residence (ration card, electricity bill, or Aadhaar), income certificate for EWS category (annual family income below Rs. 1 lakh), and caste certificate for SC/ST/OBC categories."),
    Document(id="rte_application", text="RTE admission applications are submitted through the state education department portal. The lottery-based allotment system randomly assigns children to schools within their neighbourhood. Parents must submit applications within the notified window, typically February to April each year."),
    Document(id="rte_school_distance", text="Under RTE, the neighbourhood school is defined as a school within one kilometre walking distance from the child's residence for Classes I to V, and within three kilometres for Classes VI to VIII. Schools must not deny admission on grounds of caste, religion, or language."),
    Document(id="naps_contract", text="The contract of apprenticeship must be sent to the Apprenticeship Adviser within seven days of execution. The contract specifies the trade, the period of training, and the stipend. Either party may terminate the contract by giving notice as specified, subject to conciliation proceedings if disputed."),
    Document(id="rte_fee", text="Private unaided schools are entitled to reimbursement from the state government for EWS and DG students at a rate not exceeding the per-child expenditure in government schools. Schools cannot charge any fee, capitation fee, or conduct a screening procedure for admission of such children."),
]

INDEX_PATH = "/tmp/rag_evals_baseline_index.json"


def build_index(retriever: DenseRetriever):
    retriever.add(SAMPLE_DOCS)
    print(f"Indexed {len(SAMPLE_DOCS)} documents")


def answer(question: str, retriever: DenseRetriever, k: int = 3) -> str:
    chunks = retriever.retrieve(question, k=k)
    context = "\n\n".join(f"[{c.doc_id}] {c.text}" for c in chunks)
    prompt = f"Answer using only the passages below. Be concise.\n\n{context}\n\nQuestion: {question}\nAnswer:"
    return llm.complete(prompt, max_tokens=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", action="store_true")
    args = parser.parse_args()

    retriever = DenseRetriever()

    if args.index or True:  # always build in-memory for demo
        build_index(retriever)

    print("Baseline RAG (type 'quit' to exit)")
    while True:
        q = input("\nQuestion: ").strip()
        if q.lower() in ("quit", "exit", "q"):
            break
        if not q:
            continue
        print(f"Answer: {answer(q, retriever)}")
