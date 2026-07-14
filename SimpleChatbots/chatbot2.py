from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

largelanguagemodel = HuggingFaceEndpoint(
    repo_id="google/gemma-4-31B-it",
    task="text-generation",
    temperature=0.5
)

chat = ChatHuggingFace(llm = largelanguagemodel)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant"),
    ("human","{question}")
])

parser = StrOutputParser()

chain = prompt | chat | parser

while True:
    question = input("Hey bro say what do you want to know : ")

    if question.lower() in ["exit", "quit"]:
        break

    response = chain.invoke({
        "question" : question
    })

    print("AI bhai : ", response)
    print("-"*50)