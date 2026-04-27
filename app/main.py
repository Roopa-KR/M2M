from fastapi import FastAPI, HTTPException

from app.config import settings
from app.schemas import (
    BatchTranslateRequest,
    BatchTranslationResponse,
    HealthResponse,
    TranslateRequest,
    TranslationResult,
)
from app.translator import service

app = FastAPI(
    title="M2M-100 Translation Backend",
    version="1.0.0",
    description="Translation API powered by Facebook M2M-100",
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_name=settings.model_name,
        device=service.device,
    )


@app.get("/v1/languages", response_model=list[str])
def list_supported_languages() -> list[str]:
    return sorted(service.supported_languages)


@app.post("/v1/translate", response_model=TranslationResult)
def translate(payload: TranslateRequest) -> TranslationResult:
    try:
        translated_text = service.translate(
            text=payload.text,
            source_language=payload.source_language,
            target_language=payload.target_language,
            max_new_tokens=payload.max_new_tokens,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Translation failed: {exc}") from exc

    return TranslationResult(
        translated_text=translated_text,
        source_language=payload.source_language,
        target_language=payload.target_language,
    )


@app.post("/v1/translate/batch", response_model=BatchTranslationResponse)
def batch_translate(payload: BatchTranslateRequest) -> BatchTranslationResponse:
    if len(payload.items) > settings.batch_max_items:
        raise HTTPException(
            status_code=400,
            detail=f"Batch size exceeds BATCH_MAX_ITEMS={settings.batch_max_items}.",
        )

    results: list[TranslationResult] = []

    for item in payload.items:
        try:
            translated_text = service.translate(
                text=item.text,
                source_language=item.source_language,
                target_language=item.target_language,
                max_new_tokens=item.max_new_tokens,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"Translation failed: {exc}") from exc

        results.append(
            TranslationResult(
                translated_text=translated_text,
                source_language=item.source_language,
                target_language=item.target_language,
            )
        )

    return BatchTranslationResponse(results=results)
