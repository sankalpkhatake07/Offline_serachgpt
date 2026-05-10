from fastapi import APIRouter, UploadFile, File
import shutil

from rag.ingest import ingest_pdf

router = APIRouter()

@router.post("/upload")
async def upload_file(file: UploadFile = File(...)):

    file_path = f"uploads/{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Ingest PDF into vector DB
    ingest_pdf(file_path)

    return {
        "message": "PDF uploaded and processed successfully",
        "filename": file.filename
    }