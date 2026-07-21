import os
from pathlib import Path
from dotenv import load_dotenv

# Force load the .env file from the exact directory this file lives in
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path)

from langchain_mistralai import ChatMistralAI
from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search, scrape_url

# Model setup
llm = ChatMistralAI(model="mistral-large-latest", temperature=0)


# ── 1st Agent (Search) ────────────────────────────────────────────────────────
def build_search_agent():
    return create_agent(
        model=llm,  # 🔄 Changed from llm= to model=
        tools=[web_search],
        system_prompt="You are a helpful research assistant specialized in gathering web information data."
    )


# ── 2nd Agent (Reader) ────────────────────────────────────────────────────────
def build_reader_agent():
    return create_agent(
        model=llm,  # 🔄 Changed from llm= to model=
        tools=[scrape_url],
        system_prompt="You are a deep reader assistant specialized in extracting clean text content from target URLs."
    )


# ── Writer Chain ──────────────────────────────────────────────────────────────
writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional."""),
])

writer_chain = writer_prompt | llm | StrOutputParser()


# ── Critic Chain ──────────────────────────────────────────────────────────────
critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])

critic_chain = critic_prompt | llm | StrOutputParser()