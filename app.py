import os
import shutil
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

app = FastAPI(title="RAG Document Q&A System")

# Initialize embeddings and LLM
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)

vectorstore = None

prompt_template = """Use the following context to answer the question.
If you don't know the answer, say "I don't know".
Keep the answer concise.

Context: {context}

Question: {question}

Answer:"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

class QuestionRequest(BaseModel):
    question: str

@app.get("/")
def home():
    return {"message": "RAG Document Q&A System is running"}

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global vectorstore
    
    # Save uploaded PDF
    file_path = f"docs/{file.filename}"
    os.makedirs("docs", exist_ok=True)
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    
    # Load and split
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(documents)
    
    # Create vectorstore
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local("faiss_index")
    
    return {
        "message": "PDF uploaded and processed successfully",
        "pages": len(documents),
        "chunks": len(chunks)
    }

@app.post("/ask")
async def ask_question(request: QuestionRequest):
    global vectorstore
    
    if vectorstore is None:
        if os.path.exists("faiss_index"):
            vectorstore = FAISS.load_local(
                "faiss_index",
                embeddings,
                allow_dangerous_deserialization=True
            )
        else:
            return {"error": "No document uploaded yet. Please upload a PDF first."}
    
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )
    
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    answer = rag_chain.invoke(request.question)
    return {"question": request.question, "answer": answer}