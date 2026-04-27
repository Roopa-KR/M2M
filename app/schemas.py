from pydantic import BaseModel, Field, field_validator


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Input text to translate")
    source_language: str = Field(..., min_length=2, description="M2M-100 language code")
    target_language: str = Field(..., min_length=2, description="M2M-100 language code")
    max_new_tokens: int | None = Field(default=None, ge=1, le=1024)

    @field_validator("text")
    @classmethod
    def strip_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text must not be blank")
        return cleaned

    @field_validator("source_language", "target_language")
    @classmethod
    def normalize_lang_code(cls, value: str) -> str:
        return value.strip().lower()


class BatchTranslateRequest(BaseModel):
    items: list[TranslateRequest] = Field(..., min_length=1)


class TranslationResult(BaseModel):
    translated_text: str
    source_language: str
    target_language: str


class BatchTranslationResponse(BaseModel):
    results: list[TranslationResult]


class HealthResponse(BaseModel):
    status: str
    model_name: str
    device: str
