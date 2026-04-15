from pydantic import BaseModel, Field


class ReviewInput(BaseModel):
    text: str = Field(..., min_length=1)
    source: str = Field(default="manual")


class PredictResponse(BaseModel):
    sentiment: str
    confidence: float
    tags: list[str]


class AnalyzeRequest(BaseModel):
    reviews: list[ReviewInput] = Field(default_factory=list)
