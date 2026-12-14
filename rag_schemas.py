from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


ResponseStatus = Literal["answered", "missing_information", "not_relevant"]


class GroundedAnswer(BaseModel):
    """Risposta del modello già validata e ancorata al contesto recuperato."""

    model_config = ConfigDict(extra="forbid")

    status: ResponseStatus = Field(
        description=(
            "answered: il contesto risponde; missing_information: la fonte "
            "pertinente non contiene il dettaglio; not_relevant: il contesto "
            "riguarda un altro argomento o un'altra struttura."
        )
    )
    answer: str = Field(
        min_length=1,
        description="Risposta in italiano basata esclusivamente sul contesto.",
    )

    @field_validator("answer")
    @classmethod
    def validate_answer(cls, value: str) -> str:
        cleaned = value.strip()
        reserved_values = {"answered", "missing_information", "not_relevant"}

        if not cleaned or cleaned.casefold() in reserved_values:
            raise ValueError(
                "answer deve contenere una risposta leggibile, non soltanto uno stato."
            )

        return cleaned
