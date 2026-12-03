"""Сервис аспектного анализа отзывов. Контракт API версии 1.0.

Запуск:  uvicorn app:app --reload
Проверка: python test_contract.py
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from rules import analyze

MAX_LEN = 5000
SUPPORTED_LANGS = {"ru", "en"}

app = FastAPI(title="Aspect Analysis API", version="1.0")


class AnalyzeRequest(BaseModel):
    text: str
    lang: str | None = None


@app.post("/analyze")
def analyze_endpoint(payload: AnalyzeRequest):
    text = payload.text

    if not text or not text.strip():
        raise HTTPException(status_code=400,
                            detail={"error": "empty_text", "message": "Текст отзыва пуст."})
    if len(text) > MAX_LEN:
        raise HTTPException(status_code=400,
                            detail={"error": "text_too_long",
                                    "message": f"Текст длиннее {MAX_LEN} символов."})
    if payload.lang is not None and payload.lang not in SUPPORTED_LANGS:
        raise HTTPException(status_code=422,
                            detail={"error": "unsupported_lang",
                                    "message": "Поддерживаются языки ru и en."})

    try:
        return analyze(text)
    except Exception:
        raise HTTPException(status_code=500,
                            detail={"error": "model_error", "message": "Внутренняя ошибка анализа."})
