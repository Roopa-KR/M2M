from __future__ import annotations

from dataclasses import dataclass
from threading import Lock

import torch
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

from app.config import settings


@dataclass
class TranslationService:
    model_name: str

    def __post_init__(self) -> None:
        self._lock = Lock()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = M2M100Tokenizer.from_pretrained(self.model_name)
        self.model = M2M100ForConditionalGeneration.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()

        self.supported_languages = set(self.tokenizer.lang_code_to_id.keys())

    def validate_language(self, language_code: str) -> None:
        if language_code not in self.supported_languages:
            supported_hint = ", ".join(sorted(list(self.supported_languages))[:25])
            raise ValueError(
                f"Unsupported language code '{language_code}'. "
                f"Use M2M-100 codes (examples: {supported_hint} ...)."
            )

    def translate(
        self,
        text: str,
        source_language: str,
        target_language: str,
        max_new_tokens: int | None = None,
    ) -> str:
        self.validate_language(source_language)
        self.validate_language(target_language)

        if len(text) > settings.max_input_chars:
            raise ValueError(
                f"Input text exceeds MAX_INPUT_CHARS={settings.max_input_chars}."
            )

        effective_max_tokens = max_new_tokens or settings.default_max_new_tokens

        with self._lock:
            self.tokenizer.src_lang = source_language
            encoded = self.tokenizer(text, return_tensors="pt", truncation=True)
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            generated_tokens = self.model.generate(
                **encoded,
                forced_bos_token_id=self.tokenizer.get_lang_id(target_language),
                max_new_tokens=effective_max_tokens,
            )
            output = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

        return output[0]


service = TranslationService(model_name=settings.model_name)
