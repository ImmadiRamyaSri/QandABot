# QandABot — RAG Document Q&A System

A production-grade AI application that allows users to upload any PDF document and ask questions in natural language. The system retrieves relevant information using semantic search and generates accurate answers using a Large Language Model.

## Architecture

- **Document Processing:** PDF loaded and split into chunks using LangChain's RecursiveCharacterTextSplitter
- **Embeddings:** HuggingFace `all-MiniLM-L6-v2` sentence transformer converts chunks into semantic vectors
- **Vector Storage:** FAISS stores and retrieves vectors using similarity search
- **LLM:** Groq API with Llama3 8B model generates accurate answers
- **API Layer:** FastAPI exposes REST endpoints for PDF upload and question answering

## Tech Stack

- Python
- LangChain
- FAISS (Facebook AI Similarity Search)
- HuggingFace Transformers
- Groq API (Llama3 8B)
- FastAPI
- python-dotenv

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| POST | `/upload` | Upload a PDF document |
| POST | `/ask` | Ask a question about the uploaded document |

## Setup and Installation

1. Clone the repository:
```bash
git clone https://github.com/ImmadiRamyaSri/QandABot.git
cd QandABot
```

2. Install dependencies:
```bash
pip install langchain langchain-community langchain-huggingface langchain-groq faiss-cpu pypdf sentence-transformers fastapi uvicorn python-dotenv
```

3. Create a `.env` file in the project root:
GROQ_API_KEY=your_groq_api_key_here

4. Get your free Groq API key at: https://console.groq.com

5. Run the application:
```bash
uvicorn app:app --reload
```

6. Open API documentation:
http://127.0.0.1:8000/docs


## Usage

1. Go to `http://127.0.0.1:8000/docs`
2. Use the `/upload` endpoint to upload any PDF document
3. Use the `/ask` endpoint to ask questions about the document in natural language

## Example

**Upload a PDF:**
```json
POST /upload
Content-Type: multipart/form-data
file: your_document.pdf
```

**Ask a question:**
```json
POST /ask
{
  "question": "What are the main topics covered in this document?"
}
```

**Response:**
```json
{
  "question": "What are the main topics covered in this document?",
  "answer": "The document covers..."
}
```

## Project Structure
QandABot/
├── app.py # FastAPI application
├── QandABot.ipynb # Development notebook
├── .env # API keys (not committed to GitHub)
├── .gitignore
└── README.md

## Key Technical Decisions

- **FAISS over other vector databases** — lightweight, no external service required, runs locally
- **all-MiniLM-L6-v2** — fast, efficient embedding model balancing speed and accuracy
- **Groq API** — free tier available, significantly faster inference than local models
- **Chunk overlap of 50 characters** — prevents context loss at chunk boundaries