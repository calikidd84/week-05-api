from openai import OpenAI
from pydantic import BaseModel
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_origin_regex=r"^http://192\.168\.\d{1,3}\.\d{1,3}:3000$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load .env into os.environ
load_dotenv()

ai_client = OpenAI(
    base_url="https://models.github.ai/inference",
    api_key=os.environ["GITHUB_TOKEN"]
)

class ChatRequest(BaseModel):
    message: str
    conversation_history: list[dict] = []

@app.post("/ai/chat")
def chat_with_assistant(request: ChatRequest):
    messages = [
        {
            "role": "system",
            "content": """You are a helpful book assistant for a personal book tracking app.
Help users discover books, discuss what they've read, and get personalized recommendations.
Be conversational, enthusiastic about books, and concise in your responses."""
        }
    ] + request.conversation_history + [
        {"role": "user", "content": request.message}
    ]

    response = ai_client.chat.completions.create(
        model="openai/gpt-4o",
        messages=messages,
        max_tokens=1024
    )

    reply = response.choices[0].message.content

    return {
        "reply": reply,
        "updated_history": request.conversation_history + [
            {"role": "user", "content": request.message},
            {"role": "assistant", "content": reply}
        ]
    }

@app.post("/ai/recommend")
def recommend_books(request: ChatRequest):
    messages = [
        {
            "role": "system",
            "content": """You are a helpful book assistant for a personal book tracking app.
Help users discover books, discuss what they've read, and get personalized recommendations.
Be conversational, enthusiastic about books, and concise in your responses."""
        }
    ] + request.conversation_history + [
        {"role": "user", "content": request.message}
    ]

    response = ai_client.chat.completions.create(
        model="openai/gpt-4o",
        messages=messages,
        max_tokens=1024
    )

    reply = response.choices[0].message.content

    return {
        "reply": reply,
        "updated_history": request.conversation_history + [
            {"role": "user", "content": request.message},
            {"role": "assistant", "content": reply}
        ]
    }
