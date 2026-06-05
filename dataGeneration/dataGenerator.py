import nltk,os
from dotenv import load_dotenv
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_community.document_loaders import UnstructuredWordDocumentLoader, DirectoryLoader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.testset import TestsetGenerator

os.environ["RAGAS_APP_TOKEN"] = ""


def test_dataCreation():
    load_dotenv("environment/p.env")

    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('averaged_perceptron_tagger')
    nltk.download('averaged_perceptron_tagger_eng')

    llm = ChatOpenAI(
        model="gpt-4",
        temperature=0
    )

    langchain_llm = LangchainLLMWrapper(llm)

    embed = OpenAIEmbeddings()

    loader = DirectoryLoader(
        path="fs11/",
        glob="**/*.docx",
        loader_cls=UnstructuredWordDocumentLoader
    )

    docs = loader.load()

    generate_embeddings = LangchainEmbeddingsWrapper(embed)

    generator = TestsetGenerator(
        llm=langchain_llm,
        embedding_model=generate_embeddings
    )

    print(generator)

    dataset = generator.generate_with_langchain_docs(
        docs,
        testset_size=20
    )

    for i in dataset:
        print(i)