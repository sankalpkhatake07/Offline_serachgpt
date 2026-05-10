from fastapi import APIRouter
from pydantic import BaseModel

from rag.query import ask_pdf

router = APIRouter()

class ChatRequest(BaseModel):
    message: str

@router.post("/chat")
def chat(req: ChatRequest):

    response = ask_pdf(req.message)

    return {
        "response": response
    }