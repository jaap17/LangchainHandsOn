from langchain_ollama import OllamaLLM

# Using Ollama - completely free, runs locally!
llm = OllamaLLM(model="llama2", temperature=0.7)

name = llm.invoke("I want to open an Indian restaurant. Suggest a fancy name for it.")
print(name)