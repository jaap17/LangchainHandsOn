from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import LLMChain, SimpleSequentialChain

# Initialize the Ollama LLM with llama2
llm = OllamaLLM(model="llama2", temperature=0.7)

# First Chain: Generate a restaurant name
first_prompt = PromptTemplate(
    input_variables=["cuisine"],
    template="I want to open a restaurant for {cuisine} food. Suggest only one fancy name for this restaurant. Only provide the name, nothing else."
)
chain_one = LLMChain(llm=llm, prompt=first_prompt)

# Second Chain: Generate menu items based on the restaurant name
second_prompt = PromptTemplate(
    input_variables=["restaurant_name"],
    template="Suggest 5 menu items for {restaurant_name}. Return as a numbered list."
)
chain_two = LLMChain(llm=llm, prompt=second_prompt)

# Combine chains into a Sequential Chain
# The output of chain_one becomes the input of chain_two
sequential_chain = SimpleSequentialChain(
    chains=[chain_one, chain_two],
    verbose=True  # This will show the intermediate steps
)

# Execute the chain
print("=" * 50)
print("Single Sequential Chain Example")
print("=" * 50)

cuisine_type = "Indian"
print(f"\nInput: {cuisine_type} cuisine\n")

result = sequential_chain.invoke(cuisine_type)

print("\n" + "=" * 50)
print("Final Result:")
print("=" * 50)
print(result["output"])