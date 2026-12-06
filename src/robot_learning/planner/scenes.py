"""Named layouts for the language requests: what each table is called and where it is.

The geometry comes from the carry scenario (``envs.carry``); a layout only names the three
tables and the box, the way a person in that room would refer to them. "Left" and "right" are
the robot's left and right as it faces the source table. Dev requests use layouts A and B,
test requests use C and D, so names seen while writing rules and prompts never appear in test.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Table:
    role: str  # "source", "left" or "right"
    name: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class Layout:
    layout_id: str
    split: str
    tables: tuple[Table, Table, Table]
    box_name: str
    box_aliases: tuple[str, ...]

    def table(self, role: str) -> Table:
        return next(t for t in self.tables if t.role == role)

    def describe(self) -> str:
        src, left, right = self.table("source"), self.table("left"), self.table("right")
        return (
            f"The {self.box_name} is on the {src.name}, in front of the robot. "
            f"The {left.name} is to the robot's left. The {right.name} is to the robot's right."
        )


LAYOUTS = {
    "A": Layout(
        "A",
        "dev",
        (
            Table("source", "oak dining table", ("oak", "dining table", "wooden table")),
            Table("left", "white desk", ("white", "desk")),
            Table("right", "glass side table", ("glass", "side table")),
        ),
        "blue cardboard box",
        ("box", "carton", "cardboard box", "blue box"),
    ),
    "B": Layout(
        "B",
        "dev",
        (
            Table("source", "kitchen island", ("island",)),
            Table("left", "metal workbench", ("metal", "workbench", "bench")),
            Table("right", "walnut sideboard", ("walnut", "sideboard")),
        ),
        "brown shipping box",
        ("box", "parcel", "package", "shipping box", "brown box"),
    ),
    "C": Layout(
        "C",
        "test",
        (
            Table("source", "pine table", ("pine",)),
            Table("left", "black console table", ("black", "console", "console table")),
            Table("right", "grey writing desk", ("grey", "gray", "writing desk", "desk")),
        ),
        "small parcel",
        ("parcel", "package", "box"),
    ),
    "D": Layout(
        "D",
        "test",
        (
            Table("source", "workshop table", ("workshop",)),
            Table("left", "bamboo bench", ("bamboo", "bench")),
            Table("right", "red reading table", ("red", "reading table")),
        ),
        "plastic storage crate",
        ("crate", "storage crate", "box", "tub"),
    ),
    # step eight: fresh layouts for the fail-closed parser, written after the parsers were
    # frozen; nothing in them was used to write either rule set
    "E": Layout(
        "E",
        "test2",
        (
            Table("source", "marble counter", ("marble", "counter")),
            Table("left", "cherry cabinet", ("cherry", "cabinet")),
            Table("right", "steel trolley", ("steel", "trolley")),
        ),
        "green tote",
        ("tote", "bin", "box", "green tote"),
    ),
    "F": Layout(
        "F",
        "test2",
        (
            Table("source", "birch table", ("birch",)),
            Table("left", "yellow shelf unit", ("yellow", "shelf", "shelf unit")),
            Table("right", "teak bench", ("teak", "bench")),
        ),
        "shoe box",
        ("shoebox", "box", "carton"),
    ),
}
