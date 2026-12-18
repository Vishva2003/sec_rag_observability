from typing import Literal

from pydantic import BaseModel, Field


class Route(BaseModel):
    question_type: Literal["factual_lookup", "narrative", "comparison", "out_of_scope"]
    tickers: list[str] = Field(default_factory=list)


class Fact(BaseModel):
    ticker: str
    statement: str = Field(max_length=300)
    source: int


class Facts(BaseModel):
    facts: list[Fact] = Field(max_length=12)