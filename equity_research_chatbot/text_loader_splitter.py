# Fix SSL certificate issue and download NLTK data
# import ssl
# import nltk

# try:
#     _create_unverified_https_context = ssl._create_unverified_context
# except AttributeError:
#     pass
# else:
#     ssl._create_default_https_context = _create_unverified_https_context

# # Download required NLTK data
# try:
#     nltk.download('punkt_tab')
#     nltk.download('averaged_perceptron_tagger_eng')
#     print("NLTK data downloaded successfully!")
# except Exception as e:
#     print(f"Note: NLTK download had issues: {e}")

# Structured Data Loading library import
from langchain_community.document_loaders import TextLoader, UnstructuredURLLoader
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

loader = TextLoader("nvidia_news_chunk.txt")
data = loader.load()
print(data[0].metadata)

loader = UnstructuredURLLoader(
    urls = [
        "http://www.moneycontrol.com/news/business/banks/hdfc-bank-re-appoints-sanmoy-chakrabarti-as-chief-risk-officer-11259771.html",
        "http://www.moneycontrol.com/news/business/markets/market-corrects-post-rbi-ups-inflation-forecast-icrr-bet-on-these-top-10-rate-sensitive-stocks-ideas-11142611.html"
    ]
)
data = loader.load()
print(len(data))
print(data[0].page_content[:500])  # Print first 500 characters of the first document

## Text splitting logic to reduce the size of each document chunk to make prompt search efficient
text_splitter = CharacterTextSplitter(
    separator="\n",
    chunk_size=200,
    chunk_overlap=0
)

chunked_data = text_splitter.split_documents(data)
print(f"Number of chunks created: {len(chunked_data)}")
print(chunked_data[0].page_content)  # Print content of the first chunk

recursive_text_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", " ", ""],
    chunk_size=200,
    chunk_overlap=0
)
recursive_chunked_data = recursive_text_splitter.split_documents(data)
print(f"Number of chunks created with recursive splitter: {len(recursive_chunked_data)}")
print(recursive_chunked_data[0].page_content)  # Print content of the first chunk