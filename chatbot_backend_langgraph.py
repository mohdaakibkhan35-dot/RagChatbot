
import os
import sqlite3
import tempfile
import requests

from typing import TypedDict, Annotated, Dict, Any, Optional

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.tools import DuckDuckGoSearchRun

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import ToolNode, tools_condition




load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")



llm = ChatOpenAI(
    base_url="https://api.aicredits.in/v1",
    model="gpt-4o-mini",
    api_key=API_KEY,
    temperature=0.7
)



embeddings = OpenAIEmbeddings(
    base_url="https://api.aicredits.in/v1",
    model="text-embedding-3-small",
    api_key=API_KEY
)



_THREAD_RETRIEVERS: Dict[str, Any] = {}
_THREAD_METADATA: Dict[str, dict] = {}


def get_retriever(thread_id: Optional[str]):
    """Fetch retriever for a particular thread."""

    if thread_id and thread_id in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[thread_id]

    return None


def ingest_pdf(
    file_bytes: bytes,
    thread_id: str,
    filename: Optional[str] = None
) -> dict:
    """
    Load PDF, split into chunks,
    create FAISS vector store and retriever.
    """

    if not file_bytes:
        raise ValueError("No bytes received for PDF ingestion.")

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as temp_file:

        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=80,
            separators=["\n\n", "\n", " ", ""]
        )

        chunks = splitter.split_documents(docs)

        if not chunks:
            raise ValueError("No text found in the uploaded PDF.")

        vector_store = FAISS.from_documents(
            chunks,
            embeddings
        )

        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )

        _THREAD_RETRIEVERS[str(thread_id)] = retriever

        _THREAD_METADATA[str(thread_id)] = {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks)
        }

        return {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks)
        }

    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass


search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def web_search(query: str) -> str:
    """Search the web for useful information."""

    try:
        return search_tool.run(query)

    except Exception as e:
        return f"Web search unavailable: {str(e)}"




@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price using Alpha Vantage.
    Example: AAPL, IBM, MSFT.
    """

    api_key = os.getenv("STOCK_API_KEY")

    if not api_key:
        return {"error": "STOCK_API_KEY is missing."}

    url = "https://www.alphavantage.co/query"

    params = {
        "function": "GLOBAL_QUOTE",
        "symbol": symbol,
        "apikey": api_key
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=20
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as e:
        return {"error": str(e)}




@tool
def calculator(
    first_num: float,
    second_num: float,
    operation: str
) -> dict:
    """
    Perform arithmetic operations.
    Supported: add, sub, mul, div.
    """

    try:

        if operation == "add":
            result = first_num + second_num

        elif operation == "sub":
            result = first_num - second_num

        elif operation == "mul":
            result = first_num * second_num

        elif operation == "div":

            if second_num == 0:
                return {"error": "Division by zero is not allowed."}

            result = first_num / second_num

        else:
            return {"error": "Unsupported operation."}

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result
        }

    except Exception as e:
        return {"error": str(e)}



@tool
def rag_tool(
    query: str,
    config: RunnableConfig
) -> dict:
    """
    Retrieve relevant information from
    the PDF uploaded in the current thread.

    Thread ID is obtained automatically
    from LangGraph runtime configuration.
    """

    thread_id = config.get(
        "configurable", {}
    ).get("thread_id")

    retriever = get_retriever(thread_id)

    if retriever is None:

        return {
            "error": "No document indexed for this chat. Upload a PDF first.",
            "query": query
        }

    try:

        results = retriever.invoke(query)

        context = [
            doc.page_content for doc in results
        ]

        metadata = [
            doc.metadata for doc in results
        ]

        return {
            "query": query,
            "context": context,
            "metadata": metadata,
            "source_file": _THREAD_METADATA.get(
                str(thread_id), {}
            ).get("filename")
        }

    except Exception as e:
        return {"error": str(e)}



tools = [
    rag_tool,
    calculator,
    get_stock_price,
    web_search
]

llm_with_tools = llm.bind_tools(tools)



class ChatState(TypedDict):

    messages: Annotated[
        list[BaseMessage],
        add_messages
    ]



def chat_node(
    state: ChatState,
    config: RunnableConfig
):

    """
    Main LLM node.
    Decides whether to answer directly
    or call a tool.
    """

    thread_id = config.get(
        "configurable", {}
    ).get("thread_id")

    system_message = SystemMessage(
        content=(
            "You are a helpful AI assistant. "

            "If the user asks questions about an uploaded PDF, "
            "always use the rag_tool. "

            "The rag_tool automatically identifies the current "
            "thread ID, so use it for document retrieval. "

            "If no document is available, ask the user to upload "
            "a PDF. Do not invent document contents. "

            "Use web_search for current web information. "

            "Use get_stock_price for stock-related queries. "

            "Use calculator for mathematical operations. "

            f"Current conversation thread ID: {thread_id}"
        )
    )

    messages = [
        system_message,
        *state["messages"]
    ]

    response = llm_with_tools.invoke(
        messages,
        config=config
    )

    return {
        "messages": [response]
    }




tool_node = ToolNode(tools)



conn = sqlite3.connect(
    database="chatbot.db",
    check_same_thread=False
)

checkpointer = SqliteSaver(conn)


checkpointer.setup()

graph = StateGraph(ChatState)

graph.add_node(
    "chat_node",
    chat_node
)

graph.add_node(
    "tools",
    tool_node
)

graph.add_edge(
    START,
    "chat_node"
)

graph.add_conditional_edges(
    "chat_node",
    tools_condition
)

graph.add_edge(
    "tools",
    "chat_node"
)




chatbot = graph.compile(
    checkpointer=checkpointer
)




def retrieve_all_thread():
    """
    Retrieve all conversation thread IDs
    stored in SQLite checkpoints.
    """

    all_threads = set()

    for checkpoint in checkpointer.list(None):

        thread_id = checkpoint.config.get(
            "configurable", {}
        ).get("thread_id")

        if thread_id:
            all_threads.add(thread_id)

    return list(all_threads)

print("Chatbot backend initialized successfully!")

