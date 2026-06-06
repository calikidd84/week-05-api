import os

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from pydantic import BaseModel
from sqlalchemy import func, inspect, or_, text
from sqlalchemy.orm import Session

from database import SessionLocal, engine, get_db
from model import Book
from schemas import BookCreate, BookResponse, BookUpdate
from models import Base
from seed import seed_books


load_dotenv()

Base.metadata.create_all(bind=engine)


def ensure_book_schema():
    inspector = inspect(engine)
    if not inspector.has_table("books"):
        return

    column_names = {column["name"] for column in inspector.get_columns("books")}
    statements = []
    if "genre" not in column_names:
        statements.append(
            "ALTER TABLE books ADD COLUMN genre VARCHAR(80) NOT NULL DEFAULT 'Fiction'"
        )
    if "description" not in column_names:
        statements.append(
            "ALTER TABLE books ADD COLUMN description TEXT NOT NULL DEFAULT ''"
        )

    if not statements:
        return

    with engine.begin() as connection:
        for statement in statements:
            connection.execute(text(statement))

app = FastAPI(title="Book Tracker API", version="3.0.0")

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


@app.on_event("startup")
def seed_empty_database():
    ensure_book_schema()
    db = SessionLocal()
    try:
        if db.query(Book).count() == 0:
            seed_books()
    finally:
        db.close()

class ChatRequest(BaseModel):
    message: str
    conversation_history: list[dict] = []


def get_ai_client():
    return OpenAI(
        base_url="https://models.github.ai/inference",
        api_key=os.environ["GITHUB_TOKEN"],
    )


@app.get("/")
def read_root():
    return {"message": "Welcome to the Book Tracker API!"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/books", response_model=list[BookResponse])
def get_books(
    status: str | None = None,
    genre: str | None = None,
    search: str | None = None,
    db: Session = Depends(get_db),
):
    query = db.query(Book)
    if status:
        query = query.filter(Book.status == status)
    if genre:
        query = query.filter(func.lower(Book.genre) == genre.lower())
    if search:
        pattern = f"%{search.lower()}%"
        query = query.filter(
            or_(
                func.lower(Book.title).like(pattern),
                func.lower(Book.author).like(pattern),
                func.lower(Book.genre).like(pattern),
                func.lower(Book.description).like(pattern),
            )
        )
    return query.order_by(Book.title).all()


@app.get("/books/stats")
def get_stats(db: Session = Depends(get_db)):
    total = db.query(Book).count()
    want_to_read = db.query(Book).filter(Book.status == "want_to_read").count()
    reading = db.query(Book).filter(Book.status == "reading").count()
    read = db.query(Book).filter(Book.status == "read").count()
    average_rating = (
        db.query(Book)
        .filter(Book.status == "read")
        .with_entities(func.avg(Book.rating))
        .scalar()
        or 0
    )
    by_genre = (
        db.query(Book.genre, func.count(Book.id))
        .group_by(Book.genre)
        .order_by(Book.genre)
        .all()
    )
    return {
        "total": total,
        "want_to_read": want_to_read,
        "reading": reading,
        "read": read,
        "average_rating": round(float(average_rating), 2),
        "by_genre": {genre: count for genre, count in by_genre},
    }


@app.get("/books/{book_id}", response_model=BookResponse)
def get_book(book_id: int, db: Session = Depends(get_db)):
    book = db.query(Book).filter(Book.id == book_id).first()
    if not book:
        raise HTTPException(status_code=404, detail="Book not found")
    return book


@app.post("/books", response_model=BookResponse, status_code=201)
def create_book(data: BookCreate, db: Session = Depends(get_db)):
    book = Book(**data.model_dump())
    db.add(book)
    db.commit()
    db.refresh(book)
    return book


@app.put("/books/{book_id}", response_model=BookResponse)
def update_book(book_id: int, data: BookUpdate, db: Session = Depends(get_db)):
    book = db.query(Book).filter(Book.id == book_id).first()
    if not book:
        raise HTTPException(status_code=404, detail="Book not found")
    for key, value in data.model_dump(exclude_unset=True).items():
        setattr(book, key, value)
    db.commit()
    db.refresh(book)
    return book


@app.delete("/books/{book_id}", status_code=204)
def delete_book(book_id: int, db: Session = Depends(get_db)):
    book = db.query(Book).filter(Book.id == book_id).first()
    if not book:
        raise HTTPException(status_code=404, detail="Book not found")
    db.delete(book)
    db.commit()
    return Response(status_code=204)


@app.post("/ai/chat")
def chat_with_assistant(request: ChatRequest):
    messages = [
        {
            "role": "system",
            "content": os.environ.get(
                "CONTEXT_MESSAGE",
                "You are a helpful assistant. Answer the user's questions to the best of your ability.",
            ),
        }
    ] + request.conversation_history + [
        {"role": "user", "content": request.message}
    ]

    response = get_ai_client().chat.completions.create(
        model=os.environ.get("MODEL_NAME", "openai/gpt-4o"),
        messages=messages,
        max_tokens=1024,
    )

    reply = response.choices[0].message.content

    return {
        "reply": reply,
        "updated_history": request.conversation_history
        + [
            {"role": "user", "content": request.message},
            {"role": "assistant", "content": reply},
        ],
    }


GENRE_ALIASES = {
    "science fiction": "sci-fi",
    "scifi": "sci-fi",
    "sci fi": "sci-fi",
    "sci-fi": "sci-fi",
    "comic": "comic books",
    "comics": "comic books",
    "comic book": "comic books",
    "comic books": "comic books",
    "manga": "manga",
    "fantasy": "fantasy",
    "fiction": "fiction",
    "nonfiction": "non-fiction",
    "non fiction": "non-fiction",
    "non-fiction": "non-fiction",
    "sports": "sports",
    "sport": "sports",
    "software": "software",
    "programming": "software",
    "coding": "software",
    "business": "business",
    "startup": "business",
    "how to": "how-to guides",
    "how-to": "how-to guides",
    "guide": "how-to guides",
    "guides": "how-to guides",
}

STOP_WORDS = {
    "about",
    "anything",
    "book",
    "books",
    "can",
    "find",
    "for",
    "give",
    "like",
    "me",
    "recommend",
    "recommendation",
    "recommendations",
    "show",
    "something",
    "that",
    "the",
    "want",
    "with",
}


def normalize_text(value: str):
    return value.lower().replace("-", " ")


def get_request_terms(message: str):
    normalized = normalize_text(message)
    return [
        word.strip(".,!?;:()[]{}\"'")
        for word in normalized.split()
        if len(word.strip(".,!?;:()[]{}\"'")) > 2
        and word.strip(".,!?;:()[]{}\"'") not in STOP_WORDS
    ]


def get_requested_genre(message: str):
    normalized = normalize_text(message)
    for alias, genre in sorted(GENRE_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        if normalize_text(alias) in normalized:
            return genre
    return None


def score_book(book: Book, terms: list[str], requested_genre: str | None):
    searchable = normalize_text(
        f"{book.title} {book.author} {book.genre} {book.description}"
    )
    score = 0
    if requested_genre and normalize_text(book.genre) == normalize_text(requested_genre):
        score += 20
    for term in terms:
        if term in searchable:
            score += 3
        if term in normalize_text(book.title):
            score += 4
        if term in normalize_text(book.genre):
            score += 5
    if book.rating:
        score += book.rating
    return score


def get_recommendation_candidates(db: Session, message: str, limit: int = 5):
    books = db.query(Book).all()
    requested_genre = get_requested_genre(message)
    terms = get_request_terms(message)

    scored_books = [
        (score_book(book, terms, requested_genre), book)
        for book in books
    ]
    matches = [
        book
        for score, book in sorted(
            scored_books,
            key=lambda item: (item[0], item[1].rating or 0, item[1].title),
            reverse=True,
        )
        if score > 0
    ]

    if matches:
        return matches[:limit]

    return (
        db.query(Book)
        .order_by(Book.rating.desc().nullslast(), Book.title)
        .limit(limit)
        .all()
    )


def build_recommendation_reply(candidates: list[Book], message: str):
    if not candidates:
        return "I could not find any books in the database yet. Try seeding the database first."

    intro = "Here are database-backed recommendations"
    requested_genre = get_requested_genre(message)
    if requested_genre:
        intro += f" for {requested_genre}"
    intro += ":"

    lines = [intro]
    for index, book in enumerate(candidates, start=1):
        rating = f", rating {book.rating}/5" if book.rating else ""
        lines.append(
            f"{index}. {book.title} by {book.author} "
            f"({book.genre}{rating}) - {book.description}"
        )
    return "\n".join(lines)


@app.post("/ai/recommend")
def recommend_books(request: ChatRequest, db: Session = Depends(get_db)):
    candidates = get_recommendation_candidates(db, request.message)
    reply = build_recommendation_reply(candidates, request.message)

    return {
        "reply": reply,
        "matches": [BookResponse.model_validate(book).model_dump() for book in candidates],
        "updated_history": request.conversation_history
        + [
            {"role": "user", "content": request.message},
            {"role": "assistant", "content": reply},
        ],
    }
