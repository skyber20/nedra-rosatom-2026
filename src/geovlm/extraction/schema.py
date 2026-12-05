"""The observations a VLM can return from one original raster."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Pixel = Annotated[int, Field(ge=0)]
Point = Annotated[list[Pixel], Field(min_length=2, max_length=2)]
Box = Annotated[list[Pixel], Field(min_length=4, max_length=4)]
OreBand = Literal["<0.01%", ">=0.01%"]


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Text(Observation):
    raw: str
    box: Box


class Mark(Observation):
    point: Point | None
    label: Text | None


class Water(Mark):
    value_type: Literal["depth_m", "elevation_m"] | None
    horizon: str | None


class Layer(Observation):
    lithology_ids: list[str] | None
    pattern_box: Box | None
    base_point: Point | None
    base_kind: Literal["contact", "well_bottom"] | None


class OreCrossing(Observation):
    band: OreBand | None
    top: Point | None
    bottom: Point | None


class Well(Observation):
    number: Text | None
    collar: Mark | None
    bottom: Mark | None
    water: list[Water] | None
    layers: list[Layer] | None
    ore_crossings: list[OreCrossing] | None
    ore_captions: list[Text] | None


class Section(Observation):
    box: Box
    title: Text | None
    vertical_scale: Text | None
    elevation_lines: list[Mark] | None
    wells: list[Well] | None


class SheetExtraction(Observation):
    sections: list[Section] | None
