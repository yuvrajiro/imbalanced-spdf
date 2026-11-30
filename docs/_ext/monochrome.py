"""Monochrome Pygments styles.

Every shipped Pygments theme uses hue to separate tokens. The docs use none, so
syntax is carried by weight and by the same four-value grey ramp as the rest of
the design:

    #111111  ink      keywords, names, headings
    #5c5c5c  mid      strings, numbers, operators
    #767676  muted    comments
    #a3a3a3  pale     punctuation

Weight does the work colour normally would: keywords bold, comments italic.
"""

from pygments.style import Style
from pygments.token import (Comment, Error, Generic, Keyword, Literal, Name,
                            Number, Operator, Punctuation, String, Text,
                            Whitespace)

_LIGHT = {"ink": "#111111", "mid": "#5c5c5c", "muted": "#767676",
          "pale": "#a3a3a3", "bg": "#fafafa"}
_DARK = {"ink": "#f2f2f2", "mid": "#b4b4b4", "muted": "#8a8a8a",
         "pale": "#6e6e6e", "bg": "#141414"}


def _rules(c):
    return {
        Text: c["ink"],
        Whitespace: "",
        Error: f"{c['ink']} bold",

        Comment: f"italic {c['muted']}",
        Comment.Preproc: f"italic {c['muted']}",

        Keyword: f"bold {c['ink']}",
        Keyword.Constant: f"bold {c['ink']}",
        Keyword.Type: f"bold {c['mid']}",

        Operator: c["mid"],
        Operator.Word: f"bold {c['ink']}",
        Punctuation: c["pale"],

        Name: c["ink"],
        Name.Builtin: c["mid"],
        Name.Function: f"bold {c['ink']}",
        Name.Class: f"bold {c['ink']}",
        Name.Decorator: f"italic {c['mid']}",
        Name.Attribute: c["ink"],
        Name.Variable: c["ink"],
        Name.Namespace: f"bold {c['ink']}",
        Name.Exception: f"bold {c['ink']}",

        String: c["mid"],
        String.Doc: f"italic {c['muted']}",
        String.Escape: f"bold {c['mid']}",
        Number: c["mid"],
        Literal: c["mid"],

        Generic.Heading: f"bold {c['ink']}",
        Generic.Subheading: f"bold {c['mid']}",
        Generic.Deleted: c["muted"],
        Generic.Inserted: c["ink"],
        Generic.Emph: "italic",
        Generic.Strong: "bold",
        Generic.Prompt: c["pale"],
        Generic.Output: c["mid"],
        Generic.Traceback: c["ink"],
    }


class MonochromeLight(Style):
    """Grey-ramp syntax highlighting for the light theme."""

    name = "monochrome-light"
    background_color = _LIGHT["bg"]
    highlight_color = "#ececec"
    line_number_color = _LIGHT["pale"]
    styles = _rules(_LIGHT)


class MonochromeDark(Style):
    """Grey-ramp syntax highlighting for the dark theme."""

    name = "monochrome-dark"
    background_color = _DARK["bg"]
    highlight_color = "#242424"
    line_number_color = _DARK["pale"]
    styles = _rules(_DARK)
