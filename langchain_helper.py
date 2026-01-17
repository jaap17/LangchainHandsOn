from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import LLMChain, SequentialChain


def get_restaurant_name_and_items(cuisine):
    llm = OllamaLLM(model="llama2", temperature=0.7)

    # First Chain: Generate a restaurant name
    first_prompt = PromptTemplate(
        input_variables=["cuisine"],
        template="I want to open a restaurant for {cuisine} food. Suggest only one fancy name for this restaurant. Only provide the name, nothing else."
    )
    chain_one = LLMChain(llm=llm, prompt=first_prompt, output_key="restaurant_name")

    # Second Chain: Generate menu items based on the restaurant name
    second_prompt = PromptTemplate(
        input_variables=["restaurant_name", "dietary_preferences"],
        template="Suggest 5 menu items for {restaurant_name} with {dietary_preferences} preferences. Return as a numbered list."
    )
    chain_two = LLMChain(llm=llm, prompt=second_prompt, output_key="menu_items")

    # Combine chains into a Sequential Chain
    # The output of chain_one becomes the input of chain_two
    sequential_chain = SequentialChain(
        chains=[chain_one, chain_two],
        input_variables=["cuisine", "dietary_preferences"],
        output_variables=["restaurant_name", "menu_items"],
        verbose=True  # This will show the intermediate steps
    )

    # Execute the chain
    print("=" * 50)
    print("Single Sequential Chain Example")
    print("=" * 50)

    cuisine_type = cuisine
    print(f"\nInput: {cuisine_type} cuisine\n")

    result = sequential_chain({"cuisine": cuisine_type, "dietary_preferences": "vegetarian"})

    print("\n" + "=" * 50)
    print("Final Result:", result)
    print("=" * 50)
    return result
