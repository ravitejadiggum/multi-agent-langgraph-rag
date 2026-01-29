from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from pydantic import BaseModel

from sse_starlette.sse import EventSourceResponse
import asyncio

from app.graph.orchestrator import build_graph


# Build LangGraph Multi-Agent System
graph = build_graph()


# FastAPI App Setup

app = FastAPI(
    title="Multi-Agent LangGraph RAG Chatbot",
    description="Finance, Health, Tech, MotoGP, Sports Agents with Streaming UI",
    version="2.0"
)


# Mount Templates + Static Files
templates = Jinja2Templates(directory="app/templates")
app.mount("/static", StaticFiles(directory="app/static"), name="static")


#  Thread ID for Memory Session
THREAD_ID = "web-session-1"



# Request Schema
class ChatRequest(BaseModel):
    query: str


# Response Schema
class ChatResponse(BaseModel):
    answer: str


# Home Route → Loads index.html UI
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request}
    )


# Normal Chat Endpoint (Non-Streaming)
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):

    result = graph.invoke(
        {"query": request.query},
        config={"configurable": {"thread_id": THREAD_ID}}
    )

    return {"answer": result["response"]}



# Streaming Chat Endpoint (Browser Streaming SSE)

@app.get("/chat-stream")
async def chat_stream(query: str):
    """
    Streams chatbot response word-by-word using SSE
    """

    async def event_generator():

        # Run LangGraph once
        result = graph.invoke(
            {"query": query},
            config={"configurable": {"thread_id": THREAD_ID}}
        )

        answer = result["response"]

        # Stream response gradually (word by word)
        for word in answer.split():
            yield {"data": word + " "}
            await asyncio.sleep(0.05)

    return EventSourceResponse(event_generator())
