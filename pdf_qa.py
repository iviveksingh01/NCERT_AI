import os
import math
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI  # Removed unused ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()

loader = PyPDFLoader("database.pdf")
pages = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(pages)
print(f"Split into {len(chunks)} chunks")  # Fixed typo

# 🔥 ONLY DO BATCHED EMBEDDING — NO standalone FAISS.from_documents!
embeddings = OpenAIEmbeddings()
batch_size = 100
vector_store = None

for i in range(0, len(chunks), batch_size):
    batch = chunks[i:i + batch_size]
    print(f"Processing batch {i//batch_size + 1}/{math.ceil(len(chunks)/batch_size)}...")
    if vector_store is None:
        vector_store = FAISS.from_documents(batch, embeddings)
    else:
        vector_store.add_documents(batch)

# Prompt & QA chain
prompt_template = """Use the following pieces of context from an NCERT textbook to answer the question at the end. 
Be precise, concise, and use simple language suitable for students.

{context}

Question: {question}
Answer:"""

PROMPT = PromptTemplate(
    template=prompt_template, input_variables=["context", "question"]
)

llm = ChatOpenAI(model="gpt-4o", temperature=0)
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vector_store.as_retriever(),
    return_source_documents=True,
    chain_type_kwargs={"prompt": PROMPT}
)

# Chat loop
while True:
    print("\n📚 Your NCERT Agent is ready! (Type 'bye' to exit)")
    you = input("Ask queries: ")
    if you.lower() == 'bye':
        print("Goodbye!")
        break
        
    result = qa_chain.invoke({"query": you})
    print("\n🤖 ncert_AI:", result["result"].strip())
    print("\n📎 Source chunks used:")
    for doc in result["source_documents"]:
        print(doc.page_content[:200] + "....")