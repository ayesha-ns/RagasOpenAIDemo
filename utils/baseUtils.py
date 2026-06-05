import requests
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import LLMContextRecall
from ragas.metrics import LLMContextPrecisionWithReference
from ragas.metrics import ContextEntityRecall
from ragas import SingleTurnSample

def retrieve_context(url, question, chat_history):
    responseDict = requests.post(
        url=url,
        json={
            "question": question,
            "chat_history": chat_history
        }
    ).json()

    retrieved_docs = responseDict.get("retrieved_docs", [])

    contexts = [doc["page_content"] for doc in retrieved_docs[:]]
    return contexts

def generate_score_single_turn(reference, question, contexts):
    sample = SingleTurnSample(
        user_input=question,
        retrieved_contexts=contexts,
        reference=reference
    )
    return sample

def evaluate_recall(llm):
    lang_chain_llm = LangchainLLMWrapper(llm)
    context_recall = LLMContextRecall(llm=lang_chain_llm)
    return context_recall

def evaluate_precision(llm):
    lang_chain_llm = LangchainLLMWrapper(llm)
    context_precision = LLMContextPrecisionWithReference(llm=lang_chain_llm)
    return context_precision

def evaluate_entity(llm):
    lang_chain_llm = LangchainLLMWrapper(llm)
    context_entity = ContextEntityRecall(llm=lang_chain_llm)
    return context_entity