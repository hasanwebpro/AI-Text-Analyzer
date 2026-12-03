"""A small IEEE-conference layout on top of python-docx: A4, two columns, numbered citations, equations, tables, figures.

Text markup understood by the paragraph helpers:
    *italic*   ~subscript~   ^superscript^   [@key] or [@key1;key2] citations (numbered in order of first use)
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt, RGBColor

FONT = "Times New Roman"
PAGE_W, PAGE_H = Mm(210), Mm(297)
MARGIN_TOP, MARGIN_BOTTOM, MARGIN_SIDE = Mm(19), Mm(43), Mm(14.32)
COLUMN_GAP = Mm(4.22)
TEXT_WIDTH_IN = (210 - 2 * 14.32) / 25.4
COLUMN_WIDTH_IN = (TEXT_WIDTH_IN - 4.22 / 25.4) / 2
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"

_MARKUP = re.compile(r"(\*[^*]+\*|~[^~]+~|\^[^^]+\^|\[@[^\]]+\])")
_NO_HYPHENATION = ("Paper Title", "Author", "Affiliation", "Table Number", "Table Title", "Table Text")


def _suppress_hyphenation(style: object) -> None:
    _no_hyphens(style.element.get_or_add_pPr())


def _no_hyphens(properties: object) -> None:
    flag = properties.find(qn("w:suppressAutoHyphens"))
    if flag is None:
        properties.insert_element_before(
            OxmlElement("w:suppressAutoHyphens"),
            "w:kinsoku", "w:wordWrap", "w:overflowPunct", "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN", "w:bidi",
            "w:adjustRightInd", "w:snapToGrid", "w:spacing", "w:ind", "w:contextualSpacing", "w:mirrorIndents",
            "w:suppressOverlap", "w:jc", "w:textDirection", "w:textAlignment", "w:textboxTightWrap", "w:outlineLvl",
            "w:divId", "w:cnfStyle", "w:rPr", "w:sectPr", "w:pPrChange",
        )


# --------------------------------------------------------------------------------------------- citations
class Citations:
    """Numbers references in the order they are first cited, as IEEE requires."""

    def __init__(self, references: dict[str, str]) -> None:
        self.references = references
        self.order: list[str] = []

    def number(self, key: str) -> int:
        if key not in self.references:
            raise KeyError(f"Unknown reference key: {key}")
        if key not in self.order:
            self.order.append(key)
        return self.order.index(key) + 1

    def label(self, keys: Sequence[str]) -> str:
        numbers = sorted(self.number(k) for k in keys)
        parts: list[str] = []
        i = 0
        while i < len(numbers):
            j = i
            while j + 1 < len(numbers) and numbers[j + 1] == numbers[j] + 1:
                j += 1
            if j - i >= 2:
                parts.append(f"[{numbers[i]}]–[{numbers[j]}]")
            else:
                parts.extend(f"[{n}]" for n in numbers[i : j + 1])
            i = j + 1
        return ", ".join(parts)

    def unused(self) -> list[str]:
        return [k for k in self.references if k not in self.order]


# --------------------------------------------------------------------------------------------- equations (OMML)
def _m(tag: str) -> str:
    return f"{{{M_NS}}}{tag}"


def _el(tag: str, *children: object) -> object:
    element = OxmlElement(f"m:{tag}")
    for child in children:
        if isinstance(child, (list, tuple)):
            for item in child:
                element.append(item)
        else:
            element.append(child)
    return element


def mr(text: str, plain: bool = False) -> object:
    """A math run; ``plain`` keeps it upright (function names, labels such as AI)."""
    run = OxmlElement("m:r")
    if plain:
        style = OxmlElement("m:sty")
        style.set(_m("val"), "p")
        run.append(_el("rPr", style))
    word_props = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    fonts.set(qn("w:ascii"), "Cambria Math")
    fonts.set(qn("w:hAnsi"), "Cambria Math")
    word_props.append(fonts)
    run.append(word_props)
    node = OxmlElement("m:t")
    node.text = text
    node.set(qn("xml:space"), "preserve")
    run.append(node)
    return run


def _arg(tag: str, content: object) -> object:
    return _el(tag, content if isinstance(content, (list, tuple)) else [content])


def frac(numerator: object, denominator: object) -> object:
    return _el("f", _arg("num", numerator), _arg("den", denominator))


def sub(base: object, subscript: object) -> object:
    return _el("sSub", _arg("e", base), _arg("sub", subscript))


def sup(base: object, superscript: object) -> object:
    return _el("sSup", _arg("e", base), _arg("sup", superscript))


def subsup(base: object, subscript: object, superscript: object) -> object:
    return _el("sSubSup", _arg("e", base), _arg("sub", subscript), _arg("sup", superscript))


def total(lower: object, upper: object | None, body: object) -> object:
    """A summation sign with limits."""
    char = OxmlElement("m:chr")
    char.set(_m("val"), "∑")
    location = OxmlElement("m:limLoc")
    location.set(_m("val"), "undOvr")
    props = _el("naryPr", char, location)
    if upper is None:
        hide = OxmlElement("m:supHide")
        hide.set(_m("val"), "1")
        props.append(hide)
    return _el("nary", props, _arg("sub", lower), _arg("sup", upper if upper is not None else []), _arg("e", body))


def sqrt(body: object) -> object:
    hide = OxmlElement("m:degHide")
    hide.set(_m("val"), "1")
    return _el("rad", _el("radPr", hide), _el("deg"), _arg("e", body))


def bar(body: object) -> object:
    position = OxmlElement("m:pos")
    position.set(_m("val"), "top")
    return _el("bar", _el("barPr", position), _arg("e", body))


def hat(body: object) -> object:
    char = OxmlElement("m:chr")
    char.set(_m("val"), "̂")
    return _el("acc", _el("accPr", char), _arg("e", body))


def func(name: str, body: object) -> object:
    """A named function such as ln, set upright with the spacing Word gives functions."""
    return _el("func", _arg("fName", mr(name, plain=True)), _arg("e", body))


def paren(body: object, left: str = "(", right: str = ")") -> object:
    begin, end = OxmlElement("m:begChr"), OxmlElement("m:endChr")
    begin.set(_m("val"), left)
    end.set(_m("val"), right)
    return _el("d", _el("dPr", begin, end), _arg("e", body))


# --------------------------------------------------------------------------------------------- low-level helpers
def _set(element: object, name: str, value: str) -> None:
    element.set(qn(name), value)


def _child(parent: object, tag: str) -> object:
    found = parent.find(qn(tag))
    if found is None:
        found = OxmlElement(tag)
        parent.append(found)
    return found


def _font(style_or_run: object, size: float, bold: bool = False, italic: bool = False, small_caps: bool = False) -> None:
    font = style_or_run.font
    font.name = FONT
    font.size = Pt(size)
    font.bold = bold
    font.italic = italic
    font.small_caps = small_caps
    font.color.rgb = RGBColor(0, 0, 0)
    fonts = style_or_run.element.get_or_add_rPr().find(qn("w:rFonts"))
    for key in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        _set(fonts, key, FONT)
    for key in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        fonts.attrib.pop(qn(key), None)


def _paragraph_format(style: object, align: int = WD_ALIGN_PARAGRAPH.JUSTIFY, before: float = 0, after: float = 0,
                      first: float = 0, left: float = 0, keep_next: bool = False, line: float = 1.0) -> None:
    fmt = style.paragraph_format
    fmt.alignment = align
    fmt.space_before, fmt.space_after = Pt(before), Pt(after)
    fmt.first_line_indent, fmt.left_indent, fmt.right_indent = Inches(first), Inches(left), Inches(0)
    fmt.line_spacing = line
    fmt.keep_with_next = keep_next
    fmt.widow_control = True


# --------------------------------------------------------------------------------------------- the document
class Paper:
    def __init__(self, citations: Citations) -> None:
        self.citations = citations
        self.doc = Document()
        self._equation = 0
        section = self.doc.sections[0]
        section.page_width, section.page_height = PAGE_W, PAGE_H
        section.top_margin, section.bottom_margin = MARGIN_TOP, MARGIN_BOTTOM
        section.left_margin = section.right_margin = MARGIN_SIDE
        section.header_distance = section.footer_distance = Mm(8)
        self._columns(section, 1)
        self._styles()
        self._settings()

    def _settings(self) -> None:
        """Current Word layout rules (not the old template's compatibility mode) and automatic hyphenation."""
        settings = self.doc.settings.element
        compat = _child(settings, "w:compat")
        for old in compat.findall(qn("w:compatSetting")):
            if old.get(qn("w:name")) == "compatibilityMode":
                compat.remove(old)
        mode = OxmlElement("w:compatSetting")
        _set(mode, "w:name", "compatibilityMode")
        _set(mode, "w:uri", "http://schemas.microsoft.com/office/word")
        _set(mode, "w:val", "15")
        compat.append(mode)
        # Settings children have a fixed schema order: hyphenation comes straight after the default tab stop.
        tab_stop = settings.find(qn("w:defaultTabStop"))
        if tab_stop is not None:
            tab_stop.addnext(OxmlElement("w:autoHyphenation"))

    # ------------------------------------------------------------------ setup
    def _styles(self) -> None:
        styles = self.doc.styles

        def make(name: str) -> object:
            if name in [s.name for s in styles]:
                return styles[name]
            style = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            style.base_style = styles["Normal"]
            return style

        normal = styles["Normal"]
        _font(normal, 10)
        _paragraph_format(normal)
        spec = {
            "Paper Title": (22, False, False, False, dict(align=WD_ALIGN_PARAGRAPH.CENTER, after=10)),
            "Author": (11, False, False, False, dict(align=WD_ALIGN_PARAGRAPH.CENTER)),
            "Affiliation": (10, False, True, False, dict(align=WD_ALIGN_PARAGRAPH.CENTER)),
            "Abstract": (9, True, False, False, dict(first=0.14, after=4)),
            "Body": (10, False, False, False, dict(first=0.17, line=1.0)),
            "Body No Indent": (10, False, False, False, dict()),
            "List Item": (10, False, False, False, dict(left=0.34, first=-0.17)),
            "Equation": (10, False, False, False, dict(align=WD_ALIGN_PARAGRAPH.LEFT, before=4, after=4)),
            "Figure": (8, False, False, False, dict(align=WD_ALIGN_PARAGRAPH.CENTER, before=6, keep_next=True)),
            "Caption": (8, False, False, False, dict(before=2, after=8)),
            "Table Number": (8, False, False, False, dict(align=WD_ALIGN_PARAGRAPH.CENTER, before=8, keep_next=True)),
            "Table Title": (8, False, False, True, dict(align=WD_ALIGN_PARAGRAPH.CENTER, after=3, keep_next=True)),
            "Table Text": (8, False, False, False, dict(align=WD_ALIGN_PARAGRAPH.LEFT)),
            "Table Note": (7.5, False, False, False, dict(before=2, after=8)),
            # Left-aligned: justifying lines that end in long web addresses leaves wide gaps.
            "Reference": (8, False, False, False, dict(align=WD_ALIGN_PARAGRAPH.LEFT, left=0.25, first=-0.25, line=0.92)),
        }
        for name, (size, bold, italic, caps, paragraph) in spec.items():
            style = make(name)
            _font(style, size, bold, italic, caps)
            _paragraph_format(style, **paragraph)
            if name in _NO_HYPHENATION:
                _suppress_hyphenation(style)
        for name, size, italic, caps, align, before, after in (
            ("Heading 1", 10, False, True, WD_ALIGN_PARAGRAPH.CENTER, 8, 4),
            ("Heading 2", 10, True, False, WD_ALIGN_PARAGRAPH.LEFT, 5, 2),
        ):
            style = styles[name]
            _font(style, size, False, italic, caps)
            _paragraph_format(style, align=align, before=before, after=after, keep_next=True)
            _suppress_hyphenation(style)

    def author_grid(self, authors: Sequence[tuple[str | None, str | None]]) -> None:
        """IEEE author blocks, three to a row with a short last row centred. Each author is (name, roll number); ``None``
        becomes a grey click-to-type slot that takes normal formatting once a name is typed into it."""
        rows = [list(authors[i : i + 3]) for i in range(0, len(authors), 3)]
        table = self.doc.add_table(rows=len(rows), cols=6)  # half-column grid, so a short row can be centred
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        props = table._tbl.tblPr
        style = props.find(qn("w:tblStyle"))
        if style is not None:
            props.remove(style)
        self._table_width(table, [TEXT_WIDTH_IN / 6] * 6)
        self._cell_margins(table, 40)
        number = 0
        for row, members in zip(table.rows, rows, strict=True):
            self._cant_split(row)
            offset = 3 - len(members)  # empty half-columns on each side of a short row
            cells = row.cells
            for position, (name, roll) in enumerate(members):
                number += 1
                first = offset + 2 * position
                cell = cells[first].merge(cells[first + 1])
                top = cell.paragraphs[0]
                top.style = self.doc.styles["Author"]
                if name:
                    top.add_run(name)
                else:
                    self._slot(top, f"Member {number} name", "Author", 100 + number)
                bottom = cell.add_paragraph(style="Affiliation")
                bottom.paragraph_format.space_after = Pt(4)
                bottom.add_run("Roll No. ")
                if roll:
                    bottom.add_run(roll)
                else:
                    self._slot(bottom, "roll number", "Affiliation", 200 + number)

    def _slot(self, paragraph: object, hint: str, style: str, identifier: int) -> None:
        """A plain-text content control showing ``hint`` until someone types over it."""
        size = self.doc.styles[style].font.size.pt

        def run_properties(colour: str | None) -> object:
            properties = OxmlElement("w:rPr")
            fonts = OxmlElement("w:rFonts")
            for key in ("w:ascii", "w:hAnsi", "w:cs"):
                _set(fonts, key, FONT)
            properties.append(fonts)
            if style == "Affiliation":
                properties.append(OxmlElement("w:i"))
            if colour:
                shade = OxmlElement("w:color")
                _set(shade, "w:val", colour)
                properties.append(shade)
            height = OxmlElement("w:sz")
            _set(height, "w:val", str(int(size * 2)))
            properties.append(height)
            return properties

        control, settings, content = OxmlElement("w:sdt"), OxmlElement("w:sdtPr"), OxmlElement("w:sdtContent")
        settings.append(run_properties(None))  # formatting of whatever gets typed
        alias = OxmlElement("w:alias")
        _set(alias, "w:val", hint)
        control_id = OxmlElement("w:id")
        _set(control_id, "w:val", str(identifier))
        for child in (alias, control_id, OxmlElement("w:showingPlcHdr"), OxmlElement("w:text")):
            settings.append(child)
        run = OxmlElement("w:r")
        run.append(run_properties("808080"))
        text = OxmlElement("w:t")
        text.text = f"[{hint}]"
        run.append(text)
        content.append(run)
        control.append(settings)
        control.append(content)
        paragraph._p.append(control)

    def _columns(self, section: object, count: int) -> None:
        cols = _child(section._sectPr, "w:cols")
        _set(cols, "w:num", str(count))
        _set(cols, "w:space", str(int(round(COLUMN_GAP / 635))))  # twips
        _set(cols, "w:equalWidth", "1")

    def two_columns(self) -> None:
        """Everything after this point is set in two columns (a continuous section break)."""
        section = self.doc.add_section(WD_SECTION.CONTINUOUS)
        self._columns(section, 2)

    # ------------------------------------------------------------------ text
    def _runs(self, paragraph: object, text: str, bold: bool | None = None, italic: bool | None = None, size: float | None = None) -> None:
        for token in _MARKUP.split(text):
            if not token:
                continue
            style: dict[str, bool] = {}
            if token.startswith("[@"):
                keys = [k.strip().lstrip("@") for k in token[2:-1].split(";")]
                token = self.citations.label(keys)
            elif token[0] == "*" and token[-1] == "*" and len(token) > 2:
                token, style = token[1:-1], {"italic": True}
            elif token[0] == "~" and token[-1] == "~" and len(token) > 2:
                token, style = token[1:-1], {"subscript": True}
            elif token[0] == "^" and token[-1] == "^" and len(token) > 2:
                token, style = token[1:-1], {"superscript": True}
            run = paragraph.add_run(token)
            if bold is not None:
                run.bold = bold
            if italic is not None:
                run.italic = italic
            if size is not None:
                run.font.size = Pt(size)
            if style.get("italic"):
                run.italic = not italic if italic else True
            if style.get("subscript"):
                run.font.subscript = True
            if style.get("superscript"):
                run.font.superscript = True

    def paragraph(self, text: str, style: str = "Body", **run_options: object) -> object:
        p = self.doc.add_paragraph(style=style)
        self._runs(p, text, **run_options)
        return p

    def link(self, label: str, url: str) -> None:
        """A label, then a clickable web address on its own line that is never split with a hyphen."""
        p = self.doc.add_paragraph(style="Body No Indent")
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        _no_hyphens(p._p.get_or_add_pPr())
        p.add_run(label)
        p.add_run().add_break()
        hyperlink = OxmlElement("w:hyperlink")
        hyperlink.set(qn("r:id"), self.doc.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
        run = p.add_run(url)
        run.font.color.rgb = RGBColor(0x05, 0x63, 0xC1)
        run.font.underline = True
        hyperlink.append(run._r)
        p._p.append(hyperlink)

    def labelled(self, label: str, text: str, style: str = "Abstract") -> object:
        """'Abstract—...' / 'Index Terms—...' lead-ins."""
        p = self.doc.add_paragraph(style=style)
        lead = p.add_run(label + "—")
        lead.bold, lead.italic = True, True
        self._runs(p, text)
        return p

    def items(self, entries: Sequence[str]) -> None:
        for number, text in enumerate(entries, 1):
            self.paragraph(f"{number}) {text}", style="List Item")

    def section_heading(self, number: str, title: str) -> None:
        p = self.doc.add_paragraph(style="Heading 1")
        p.add_run(f"{number}. {title}" if number else title)

    def subsection(self, letter: str, title: str) -> None:
        p = self.doc.add_paragraph(style="Heading 2")
        p.add_run(f"{letter}. {title}")

    def equation(self, content: Sequence[object]) -> int:
        """A centred, numbered display equation."""
        self._equation += 1
        p = self.doc.add_paragraph(style="Equation")
        stops = p.paragraph_format.tab_stops
        stops.add_tab_stop(Inches(COLUMN_WIDTH_IN / 2 - 0.1), WD_TAB_ALIGNMENT.CENTER)
        stops.add_tab_stop(Inches(COLUMN_WIDTH_IN - 0.01), WD_TAB_ALIGNMENT.RIGHT)
        p.add_run("\t")
        math = OxmlElement("m:oMath")
        for item in content:
            math.append(item)
        p._p.append(math)
        p.add_run(f"\t({self._equation})")
        return self._equation

    # ------------------------------------------------------------------ figures and tables
    def figure(self, path: Path, caption: str, number: int, width: float = COLUMN_WIDTH_IN - 0.04) -> None:
        p = self.doc.add_paragraph(style="Figure")
        p.add_run().add_picture(str(path), width=Inches(width))
        self.paragraph(f"Fig. {number}. {caption}", style="Caption")

    def wide_figure(self, path: Path, caption: str, number: int, place: str = "top") -> None:
        """A figure spanning both columns, held at the top (or bottom) of the page it is anchored on."""
        self._floating_figures([(path, caption, number)], place)

    def figure_pair(self, left: tuple[Path, str, int], right: tuple[Path, str, int], place: str = "top") -> None:
        """Two column-width figures side by side across the page, each with its own caption."""
        self._floating_figures([left, right], place)

    def _floating_figures(self, figures: Sequence[tuple[Path, str, int]], place: str) -> None:
        count = len(figures)
        table = self.doc.add_table(rows=2, cols=count)
        props = table._tbl.tblPr
        float_props = OxmlElement("w:tblpPr")
        for key, value in (("w:leftFromText", "0"), ("w:rightFromText", "0"), ("w:topFromText", "144"),
                           ("w:bottomFromText", "144"), ("w:vertAnchor", "margin"), ("w:horzAnchor", "margin"),
                           ("w:tblpXSpec", "center"), ("w:tblpYSpec", place)):
            _set(float_props, key, value)
        overlap = OxmlElement("w:tblOverlap")
        _set(overlap, "w:val", "never")
        style = props.find(qn("w:tblStyle"))
        if style is not None:
            props.remove(style)
        props.insert(0, float_props)
        props.insert(1, overlap)
        cell_width = TEXT_WIDTH_IN / count
        self._table_width(table, [cell_width] * count)
        self._cell_margins(table, 0 if count == 1 else 60)
        picture_width = TEXT_WIDTH_IN - 0.02 if count == 1 else COLUMN_WIDTH_IN - 0.1
        for column, (path, caption, number) in enumerate(figures):
            picture = table.rows[0].cells[column].paragraphs[0]
            picture.style = self.doc.styles["Figure"]
            picture.paragraph_format.space_before = Pt(0)
            picture.add_run().add_picture(str(path), width=Inches(picture_width))
            text = table.rows[1].cells[column].paragraphs[0]
            text.style = self.doc.styles["Caption"]
            text.paragraph_format.space_after = Pt(2)
            self._runs(text, f"Fig. {number}. {caption}")
        for row in table.rows:
            self._cant_split(row)

    def table(self, number: str, title: str, header: Sequence[str], rows: Sequence[Sequence[str]], widths: Sequence[float],
              note: str | None = None, align_left: Sequence[int] = (0,), group_rows: Sequence[int] = ()) -> None:
        """An IEEE table: number and title above, horizontal rules only. ``group_rows`` are sub-headings spanning the row."""
        self.paragraph(f"TABLE {number}", style="Table Number")
        self.paragraph(title, style="Table Title")
        table = self.doc.add_table(rows=len(rows) + 1, cols=len(header))
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        props = table._tbl.tblPr
        style = props.find(qn("w:tblStyle"))
        if style is not None:
            props.remove(style)
        self._table_width(table, widths)
        self._cell_margins(table, 40)
        for r, values in enumerate([list(header), *[list(row) for row in rows]]):
            row = table.rows[r]
            self._cant_split(row)
            is_group = r - 1 in group_rows
            cells = row.cells
            if is_group:
                merged = cells[0].merge(cells[-1])
                cells = [merged]
                values = values[:1]
            for c, (cell, value) in enumerate(zip(cells, values)):
                p = cell.paragraphs[0]
                p.style = self.doc.styles["Table Text"]
                p.paragraph_format.alignment = (WD_ALIGN_PARAGRAPH.LEFT if c in align_left or is_group else WD_ALIGN_PARAGRAPH.CENTER)
                p.paragraph_format.keep_with_next = r < len(rows) or note is not None  # a note stays with its table
                self._runs(p, value, bold=True if r == 0 else None, italic=True if is_group else None)
                if r == 0:
                    self._border(cell, top=8, bottom=4)
                if r == len(rows):
                    self._border(cell, bottom=8)
        if note:
            self.paragraph(note, style="Table Note")
        else:
            spacer = self.doc.add_paragraph(style="Table Note")
            spacer.paragraph_format.space_after = Pt(4)

    def _table_width(self, table: object, widths: Sequence[float]) -> None:
        table.autofit = False
        props = table._tbl.tblPr
        width = _child(props, "w:tblW")
        _set(width, "w:type", "dxa")
        _set(width, "w:w", str(int(sum(widths) * 1440)))
        layout = _child(props, "w:tblLayout")
        _set(layout, "w:type", "fixed")
        grid = table._tbl.tblGrid.findall(qn("w:gridCol"))
        for column, value in zip(grid, widths, strict=True):
            _set(column, "w:w", str(int(value * 1440)))
        for row in table.rows:
            for cell, value in zip(row.cells, widths, strict=True):
                cell.width = Inches(value)

    def _cell_margins(self, table: object, twips: int) -> None:
        margins = _child(table._tbl.tblPr, "w:tblCellMar")
        for side in ("w:left", "w:right"):
            element = _child(margins, side)
            _set(element, "w:w", str(twips))
            _set(element, "w:type", "dxa")

    def _border(self, cell: object, top: int | None = None, bottom: int | None = None) -> None:
        props = cell._tc.get_or_add_tcPr()
        borders = _child(props, "w:tcBorders")
        for side, size in (("w:top", top), ("w:bottom", bottom)):
            if size is None:
                continue
            element = _child(borders, side)
            _set(element, "w:val", "single")
            _set(element, "w:sz", str(size))
            _set(element, "w:color", "000000")
            _set(element, "w:space", "0")

    def _cant_split(self, row: object) -> None:
        props = row._tr.get_or_add_trPr()
        flag = OxmlElement("w:cantSplit")
        props.append(flag)

    # ------------------------------------------------------------------ end matter
    def reference_list(self) -> None:
        self.section_heading("", "References")
        for number, key in enumerate(self.citations.order, 1):
            p = self.doc.add_paragraph(style="Reference")
            p.paragraph_format.tab_stops.add_tab_stop(Inches(0.25))
            self._runs(p, f"[{number}]\t{self.citations.references[key]}")

    def balance_last_page(self) -> None:
        """A closing continuous section break makes Word even out the two columns of the last page."""
        section = self.doc.add_section(WD_SECTION.CONTINUOUS)
        self._columns(section, 2)
        closing = self.doc.add_paragraph(style="Reference")
        # The break and the closing paragraph are made 1 pt tall so they cannot spill onto an extra, empty page.
        for paragraph in (self.doc.paragraphs[-2], closing):
            fmt = paragraph.paragraph_format
            fmt.space_before, fmt.space_after = Pt(0), Pt(0)
            fmt.line_spacing = Pt(1)
            properties = paragraph._p.get_or_add_pPr()
            run_properties = OxmlElement("w:rPr")
            size = OxmlElement("w:sz")
            _set(size, "w:val", "2")
            run_properties.append(size)
            section_properties = properties.find(qn("w:sectPr"))
            if section_properties is not None:
                section_properties.addprevious(run_properties)
            else:
                properties.append(run_properties)

    def save(self, path: Path, title: str, author: str, subject: str) -> None:
        core = self.doc.core_properties
        core.title, core.author, core.last_modified_by, core.subject = title, author, author, subject
        core.comments = ""
        self.doc.save(str(path))
