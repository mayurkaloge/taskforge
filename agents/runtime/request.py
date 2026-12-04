from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request: str = Field(min_length=1, description="What the user asked for, in their words")
    files: list[str] = Field(default=[], description="Names of the files the user attached; tools read them by name")
    previous: dict[str, Any] | None = Field(default=None, description="When this run follows up an earlier run of the "
                                            "same job: that run's result, and what failed in it")
