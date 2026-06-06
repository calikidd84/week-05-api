from typing import Literal, Optional

from pydantic import BaseModel, conint, field_validator


BookStatus = Literal["want_to_read", "reading", "read"]


class BookBase(BaseModel):
    title: str
    author: str
    genre: str
    description: str = ""


class BookCreate(BookBase):
    status: BookStatus = "want_to_read"
    rating: Optional[conint(ge=1, le=5)] = None

    @field_validator("rating")
    @classmethod
    def rating_only_for_read(cls, value, info):
        if value is not None and info.data.get("status") != "read":
            raise ValueError('rating is only allowed when status is "read"')
        return value


class BookUpdate(BaseModel):
    title: Optional[str] = None
    author: Optional[str] = None
    genre: Optional[str] = None
    description: Optional[str] = None
    status: Optional[BookStatus] = None
    rating: Optional[conint(ge=1, le=5)] = None

    @field_validator("rating")
    @classmethod
    def rating_only_for_read(cls, value, info):
        if value is not None and info.data.get("status") != "read":
            raise ValueError('rating is only allowed when status is "read"')
        return value


class BookResponse(BookBase):
    id: int
    status: str
    rating: Optional[int]

    model_config = {"from_attributes": True}
