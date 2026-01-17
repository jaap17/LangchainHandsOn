import os
import pickle
import langchain
from langchain_ollama import OllamaLLM
from langchain_classic.chains import RetrievalQAWithSourcesChain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Initialise LLM with Ollama llama2
llm = OllamaLLM(model="llama2", temperature=0.9)

loaders = UnstructuredURLLoader(urls=[
    "https://www.moneycontrol.com/news/business/markets/wall-street-rises-as-tesla-soars-on-ai-optimism-11351111.html",
    "https://www.moneycontrol.com/news/business/tata-motors-launches-punch-icng-price-starts-at-rs-7-1-lakh-11098751.html"
])
data = loaders.load() 
len(data)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

# As data is of type documents we can directly use split_documents over split_text in order to get the chunks.
docs = text_splitter.split_documents(data)
# Create the embeddings using HuggingFace (free alternative to OpenAI)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Pass the documents and embeddings inorder to create FAISS vector index
vectorindex_llama = FAISS.from_documents(docs, embeddings)

# Storing vector index create in local
file_path="vector_index.pkl"
with open(file_path, "wb") as f:
    pickle.dump(vectorindex_llama, f)
    
if os.path.exists(file_path):
    with open(file_path, "rb") as f:
        vectorIndex = pickle.load(f)
        
chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=vectorIndex.as_retriever())

# Test retrieval first
print("\nTesting document retrieval...")
test_docs = vectorIndex.similarity_search("Tata Motors Punch iCNG price", k=2)
print(f"Found {len(test_docs)} documents")
for i, doc in enumerate(test_docs):
    print(f"\nDoc {i+1} preview: {doc.page_content[:200]}...")

query = "what is the price of Tata Motors Punch iCNG?"  # Updated to match the actual documents
# query = "what are the main features of punch iCNG?"

langchain.debug=False  # Set to True for detailed debugging

print("Invoking the chain now...")

result = chain.invoke({"question": query}, return_only_outputs=True)

print("\nChain completed! Processing results...")
print(f"Result type: {type(result)}")
print(f"Result keys: {result.keys() if isinstance(result, dict) else 'Not a dict'}")

print("\n" + "="*50)
print("QUERY RESULT:")
print("="*50)
print(f"\nQuestion: {query}")
print(f"\nAnswer: {result.get('answer', 'No answer found')}")
print(f"\nSources: {result.get('sources', 'No sources found')}")
print("="*50)