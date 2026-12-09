"""API request contract for California Housing records."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

Positive = Annotated[float, Field(gt=0)]


class Property(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    MedInc: Positive
    HouseAge: Annotated[float, Field(ge=0)]
    AveRooms: Positive
    AveBedrms: Positive
    Population: Positive
    AveOccup: Positive
    Latitude: Annotated[float, Field(ge=32, le=42.5)]
    Longitude: Annotated[float, Field(ge=-125, le=-114)]


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: Annotated[list[Property], Field(min_length=1, max_length=50)]
