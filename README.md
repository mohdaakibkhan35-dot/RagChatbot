RagChatbot
AI-powered conversational chatbot built with LangGraph, LangChain, and Streamlit, featuring PDF-based RAG, FAISS vector search, web search, stock price lookup, calculator tools, and persistent conversation history using SQLite.
AI-Powered LangGraph Chatbot

An intelligent, tool-enabled conversational AI chatbot built using **Python, LangGraph, LangChain, and Streamlit**. The application combines conversational AI, Retrieval-Augmented Generation (RAG), document processing, and external tools to provide an interactive AI assistant.

Users can upload PDF documents, ask context-aware questions, search the web, retrieve stock prices, and perform mathematical calculations through a simple Streamlit interface.

Features
 Conversational AI
- Interactive chatbot interface powered by an LLM.
- Context-aware conversations using LangGraph.
- Multiple independent conversation threads.
- Persistent conversation history using SQLite checkpoints.

 PDF-Based Question Answering (RAG)
- Upload PDF documents directly through Streamlit.
- Extract and split PDF content into smaller chunks.
- Generate embeddings using OpenAI-compatible embedding APIs.
- Store document vectors using FAISS.
- Retrieve relevant document chunks using semantic similarity.
- Ask questions based on uploaded PDF content.

 AI Tool Integration
The chatbot can intelligently select and execute tools based on user queries.

| Tool | Description |
|---|---|
| Web Search | Search for relevant information using DuckDuckGo |
| Stock Price | Retrieve stock market quotes using Alpha Vantage |
| Calculator | Perform addition, subtraction, multiplication, and division |
| RAG Tool | Retrieve relevant information from uploaded PDF documents |

 Conversation Management
- Store conversations using SQLite.
- Maintain separate contexts for different chat threads.
- Retrieve previous conversations using LangGraph checkpoints.

 Architecture

```text
                 User
                  |
                  v
          Streamlit Frontend
                  |
                  v
           LangGraph Workflow
                  |
                  v
             Chat Node
                  |
                  v
             LLM Model
                  |
          Tool Selection
                  |
       +----------+----------+
       |          |          |
       v          v          v
    Web Search  Calculator  Stock API
       |
       v
     RAG Tool
       |
       v
  FAISS Retriever
       |
       v
   PDF Documents

                  |
                  v
           SQLite Database
         (Chat Checkpoints)
```

 Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| LLM Framework | LangChain |
| Agent Workflow | LangGraph |
| Vector Database | FAISS |
| Embeddings | text-embedding-3-small |
| Language Model | GPT-4o-mini |
| Database | SQLite |
| PDF Processing | PyPDFLoader |
| Text Splitting | RecursiveCharacterTextSplitter |
| Web Search | DuckDuckGo |
| Stock API | Alpha Vantage |

 Project Structure

```text
chatbot/
│
├── Files/
│   └── Python_Programming_Guide.pdf
│
├── chatbot_backend_langgraph.py
├── chatbot_frontend.py
├── chatbot.db
├── .env
├── myenv/
└── README.md
```

 The `.env`, `myenv/`, and runtime database files should generally not be committed to GitHub.

 Installation and Setup

 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

```bash
cd YOUR_REPOSITORY
```

 2. Create a Virtual Environment

```bash
python -m venv myenv
```

Activate it on Linux / WSL:

```bash
source myenv/bin/activate
```

On Windows:

```bash
myenv\Scripts\activate
```

 3. Install Dependencies

```bash
pip install streamlit langchain langchain-openai langchain-community langchain-text-splitters langgraph langgraph-checkpoint-sqlite faiss-cpu pypdf python-dotenv requests ddgs
```

 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_api_key
STOCK_API_KEY=your_alpha_vantage_api_key
```

The LLM and embedding API are configured using an OpenAI-compatible API endpoint.

 Never commit API keys or secret credentials to GitHub.

 5. Run the Application

```bash
python -m streamlit run chatbot_frontend.py
```

Open the application in your browser:

```text
http://localhost:8501
```

  How It Works

1. The user interacts with the chatbot through the Streamlit interface.
2. The frontend sends the user's message to the LangGraph workflow.
3. The LLM processes the query and decides whether a tool is required.
4. LangGraph routes the request to the appropriate tool.
5. For PDF-related questions, the RAG tool retrieves relevant document chunks through FAISS.
6. The tool output is returned to the LLM for generating a final response.
7. LangGraph stores conversation checkpoints in SQLite.

 Future Improvements

- Persistent FAISS vector storage.
- Streaming AI responses.
- Improved chat history with conversation titles.
- Support for multiple document formats.
- Source citations and page references in PDF answers.
- User authentication and personalized chat sessions.
- Enhanced agent capabilities and additional tools.

 Author

Mohammad Aakib Khan

B.Tech – Information Technology

Interested in Artificial Intelligence, Machine Learning, Generative AI, Agentic AI, and Backend Development.

 Support

If you find this project useful, consider giving the repository a ⭐ on GitHub!
