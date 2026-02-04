from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from pydantic import BaseModel

from sse_starlette.sse import EventSourceResponse
import asyncio

from dotenv import load_dotenv
load_dotenv()

from app.graph.orchestrator import build_graph


# Build LangGraph System
graph = build_graph()

# FastAPI App
app = FastAPI(
    title="Multi-Agent LangGraph RAG Chatbot",
    description="Finance, Health, Tech, MotoGP, Sports Agents with Streaming UI",
    version="2.0"
)

# Templates + Static Mount
templates = Jinja2Templates(directory="app/templates")
app.mount("/static", StaticFiles(directory="app/static"), name="static")

# Thread ID for conversational memory
THREAD_ID = "web-session-1"


# Request Schema
class ChatRequest(BaseModel):
    query: str


# Home Page Route
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})



# Normal Chat API (POST)

@app.post("/chat")
async def chat(req: ChatRequest):

    result = graph.invoke(
        {"query": req.query},
        config={"configurable": {"thread_id": THREAD_ID}}
    )

    return {"answer": result["response"]}


# Streaming Chat API (SSE)

@app.get("/chat-stream")
async def chat_stream(query: str):

    async def event_generator():

        result = graph.invoke(
            {"query": query},
            config={"configurable": {"thread_id": THREAD_ID}}
        )

        answer = result["response"]

        # Stream response word-by-word
        for word in answer.split():
            yield {"data": word + " "}
            await asyncio.sleep(0.05)

    return EventSourceResponse(event_generator())
