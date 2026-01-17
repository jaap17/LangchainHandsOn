from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM

template = """I want to open {cuisine} restaurant. Suggest a fancy name for it."""

prompt = ChatPromptTemplate.from_template(template)

model = OllamaLLM(model="llama2")

chain = prompt | model

name = chain.invoke({"cuisine": "American"})
print(name)