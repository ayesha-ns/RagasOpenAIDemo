import os, json
from openai import OpenAI
from datasets import load_dataset

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

# Load the chat history from the JSON file
with open('/chatHistory/chatHistorySecond.json') as f:
    chat_history = json.load(f)

# ---------------------------
# 0. API KEY
# ---------------------------
os.environ["OPENAI_API_KEY"] = ""
OpenAI.api_key = os.environ["OPENAI_API_KEY"]
os.environ["HF_TOKEN"] = ""

client = OpenAI()

# ---------------------------
# 1. LOAD BEIR DATA
# ---------------------------
dataset = load_dataset("BeIR/nq", "corpus", split="corpus[:200]")
docs = [Document(page_content=doc["text"]) for doc in dataset]

# ---------------------------
# 2. CREATE EMBEDDINGS
# ---------------------------
embeddings = OpenAIEmbeddings()

# ---------------------------
# 3. CREATE VECTOR STORE (CHROMA)
# ---------------------------
vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings
)

# ---------------------------
# 4. RETRIEVE CONTEXT
# ---------------------------

def retrieve_context(question, k):
    results = vectorstore.similarity_search(question, k=k)
    return [doc.page_content for doc in results]

# ---------------------------
# 5. CALL LLM (YOUR ORIGINAL STYLE)
# ---------------------------
def generate_response(question, k):

    context = retrieve_context(question, k=k)
    prompt = f"""
    Answer the question using the context below.
    
    Conversation History:
    {chat_history}

    Context:
    {context}

    Question:
    {question}
    """

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}]
    )

    answer = response.choices[0].message.content
    return answer, context

# --------------------------- #
# 7. APPLY RUBRIC
# --------------------------- #
def evaluate_response(question, context, answer):
    rubric_prompt = f""" You are evaluating a RAG system response. Evaluate the generated answer using the rubric below. 
    RUBRIC: 5 = Excellent - Fully answers the question - Uses retrieved context correctly - No hallucinations - Maintains conversational continuity 
    4 = Good - Mostly correct - Minor omissions 
    3 = Average - Partially correct - Some missing details 
    2 = Weak - Limited grounding in context - Incomplete answer 
    1 = Poor - Hallucinated - Incorrect - Not grounded in context 
    QUESTION: {question} 
    RETRIEVED CONTEXT: {context} 
    GENERATED ANSWER: {answer} 
    Return your evaluation in this format:

        Score: <number>

        Explanation:
        <short explanation>
        """

    evaluation = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {
                "role": "user",
                "content": rubric_prompt
            }
        ]
    )

    return evaluation.choices[0].message.content


# ---------------------------
# 8. RUN PIPELINE
# ---------------------------
question = "Was the Winston campaign part of that trend?"

answer, context = generate_response(question, 5)

evaluation = evaluate_response(
    question=question,
    context=context,
    answer=answer
)

# ---------------------------
# 9. PRINT RESULTS
# ---------------------------
print("\nQUESTION:\n")
print(question)

print("\nANSWER:\n")
print(answer)

print("\nRUBRIC EVALUATION:\n")
print(evaluation)
