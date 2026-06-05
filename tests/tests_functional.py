import os, json
from dotenv import load_dotenv

from utils import baseUtils

import pytest
from langchain_openai import ChatOpenAI
from ragas.metrics import LLMContextRecall
from ragas.metrics import LLMContextPrecisionWithReference

TEST_CONTEXT = {}
@pytest.fixture(scope="session", autouse=True)
def setup_environment():
    load_dotenv("environment/p.env")
    assert os.getenv("OPENAI_API_KEY") is not None, "API KEY missing"

    with open('questions/questionsFirst.json') as f:
        TEST_CONTEXT["questions"] = json.load(f)
    with open('reference/referenceFirst.json') as f:
        TEST_CONTEXT["reference"] = json.load(f)
    with open('chatHistory/chatHistoryFirst.json') as f:
        TEST_CONTEXT["chatHistory"] = json.load(f)

@pytest.mark.asyncio
async def test_context_recall():
    question = TEST_CONTEXT["questions"]["q1"]
    context_recall = baseUtils.evaluate_recall(llm = ChatOpenAI(model="gpt-4", temperature=0))
    contexts = baseUtils.retrieve_context(os.getenv("CUSTOM_RAG"), question, [])
    sample = baseUtils.generate_score_single_turn(TEST_CONTEXT["reference"]["r1"], question, contexts)
    score = await context_recall.single_turn_ascore(sample)
    print("\nContext Recall Score:", score)
    assert score > 0.9

@pytest.mark.asyncio
async def test_context_recall_with_chat_history():
    question = TEST_CONTEXT["questions"]["q1"]
    context_recall = baseUtils.evaluate_recall(llm = ChatOpenAI(model="gpt-4", temperature=0))
    contexts = baseUtils.retrieve_context(os.getenv("CUSTOM_RAG"), question, TEST_CONTEXT["chatHistory"]["chatHistory1"])
    sample = baseUtils.generate_score_single_turn(TEST_CONTEXT["reference"]["r1"], question, contexts)
    score = await context_recall.single_turn_ascore(sample)
    print("\nContext Recall Score With Chat History:", score)
    assert score > 0.9

@pytest.mark.asyncio
async def test_context_precision():
    question = TEST_CONTEXT["questions"]["q1"]
    context_precision = baseUtils.evaluate_precision(llm = ChatOpenAI(model="gpt-4", temperature=0))
    contexts = baseUtils.retrieve_context(os.getenv("CUSTOM_RAG"), question, [])
    sample = baseUtils.generate_score_single_turn(TEST_CONTEXT["reference"]["r1"], question, contexts)
    score = context_precision.single_turn_score(sample)
    print("\nContext Precision With Reference Score:", score)
    assert score > 0.4

@pytest.mark.asyncio
async def test_context_entity_with_chat_history():
    question = TEST_CONTEXT["questions"]["q1"]
    context_entity = baseUtils.evaluate_entity(llm = ChatOpenAI(model="gpt-4", temperature=0))
    contexts = baseUtils.retrieve_context(os.getenv("CUSTOM_RAG"), question, TEST_CONTEXT["chatHistory"]["chatHistory1"])
    sample = baseUtils.generate_score_single_turn(TEST_CONTEXT["reference"]["r1"], question, contexts)
    score = await context_entity.single_turn_ascore(sample)
    print("\nContext Entity Score With Chat History:", score)
    assert score > 0.4