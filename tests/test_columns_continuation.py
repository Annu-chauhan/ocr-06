"""S9 stages 1-2: column detection with front matter and 2-4 columns, and evidence-based paragraph continuation.

Built from hand-made elements (no PDF, no OCR, no LLM). Reading order is checked by content, never by element IDs;
element IDs, coordinates, content and the element list are never changed by the structure pass.
"""

from __future__ import annotations

import copy

from src.layout.structure import (STRUCTURE_KEYS, assign_structure, column_index, column_order, find_columns,
                                  find_gutter, start_evidence)
from src.models.detection import PageType
from src.models.elements import BoundingBox, DocumentExtraction, Element, ElementType, ExtractionSource, PageExtraction

FS = 10.0
BODY = ("Body text of a synthetic column that runs over several lines so that the block counts as column evidence "
        "for the reading order.")


def el(eid, text, box, label="PARAGRAPH", etype=ElementType.PARAGRAPH, lines=3, **attrs) -> Element:
    a = {"semantic_label": label, "font_size": attrs.pop("font_size", FS), "font_name": "helv",
         "lines": [text[i::lines] for i in range(lines)] if lines > 1 else [text], **attrs}
    return Element(element_id=eid, document_id="D", page_number=attrs.pop("page", 1), element_type=etype,
                   content=text, source=ExtractionSource.PYMUPDF, coordinates=BoundingBox.from_tuple(box), attributes=a)


def page(elements, number=1) -> PageExtraction:
    for e in elements:
        e.page_number = number
    return PageExtraction(document_id="D", page_number=number, page_type=PageType.DIGITAL, width=595, height=842,
                          elements=elements)


def run(*pages) -> list[str]:
    ex = DocumentExtraction(document_id="D", pages=list(pages))
    assign_structure(ex)
    return [e.content[:12] for p in ex.pages
            for e in sorted(p.elements, key=lambda e: e.attributes["reading_index"])]


def two_column_page(author_box=(205, 82, 390, 121)) -> list[Element]:
    return [el("T", "Title of the paper", (100, 50, 495, 75), "TITLE", ElementType.HEADING, lines=1),
            el("A", "Ana Lima and Ben Okafor, Example University, ana@example.edu", author_box, "AUTHOR"),
            el("L1", "L1 " + BODY, (50, 150, 287, 230)), el("L2", "L2 " + BODY, (50, 240, 287, 320)),
            el("R1", "R1 " + BODY, (308, 150, 545, 230)), el("R2", "R2 " + BODY, (308, 240, 545, 320))]


# --- stage 1: columns -------------------------------------------------------------------------------------------
def test_author_block_across_the_gutter_no_longer_blocks_two_columns():
    p = page(two_column_page())
    assert find_gutter(p) is not None
    assert run(p) == ["Title of the", "Ana Lima and", "L1 Body text", "L2 Body text", "R1 Body text", "R2 Body text"]
    cols = {e.element_id: e.attributes.get("reading_column") for e in p.elements}
    assert cols == {"T": "full", "A": "full", "L1": "left", "L2": "left", "R1": "right", "R2": "right"}


def test_a_body_paragraph_across_the_gutter_inside_the_columns_still_blocks_columns():
    els = two_column_page()
    els.append(el("X", "X " + BODY, (205, 250, 390, 300)))  # narrow multi-line body text across the gutter
    p = page(els)
    assert find_columns(p) is None
    run(p)
    assert {e.attributes["reading_order_method"] for e in p.elements} == {"geometric"}


def test_front_matter_above_the_columns_is_read_first_and_is_not_column_evidence():
    els = [el("T", "Survey title", (150, 40, 450, 66), "TITLE", ElementType.HEADING, lines=1)]
    els += [el(f"A{k}", f"Author {k}", (x0, 78, x0 + 165, 118), "AUTHOR") for k, x0 in enumerate((40, 215, 390), 1)]
    for k, x0 in enumerate((40, 215, 390), 1):
        els += [el(f"C{k}a", f"C{k}a " + BODY, (x0, 150, x0 + 165, 260)),
                el(f"C{k}b", f"C{k}b " + BODY, (x0, 270, x0 + 165, 380))]
    p = page(els)
    gutters, top = find_columns(p)
    assert len(gutters) == 2 and top == 150 and find_gutter(p) is None  # find_gutter: two columns only
    assert run(p) == ["Survey title", "Author 1", "Author 2", "Author 3", "C1a Body tex", "C1b Body tex",
                      "C2a Body tex", "C2b Body tex", "C3a Body tex", "C3b Body tex"]
    cols = {e.element_id: e.attributes.get("reading_column") for e in p.elements}
    assert cols["A1"] is None and cols["C1a"] == "column_1" and cols["C3b"] == "column_3"
    assert [column_index(n) for n in ("left", "right", "column_1", "column_3", "full", None)] == [0, 1, 0, 2, None,
                                                                                                    None]


def test_column_order_keeps_the_old_two_column_signature():
    p = page(two_column_page())
    gx = find_gutter(p)
    order, side = column_order(p, gx)  # S8-era call: one gutter as a float, no top
    assert [e.element_id for e in order][:2] == ["T", "A"] and side["L1"] == "left" and side["R1"] == "right"


def test_structure_pass_changes_attributes_only_and_is_idempotent():
    p = page(two_column_page())
    before = [(e.element_id, e.content, e.coordinates, e.element_type) for e in p.elements]
    run(p)
    first = copy.deepcopy([e.attributes for e in p.elements])
    run(p)
    assert [(e.element_id, e.content, e.coordinates, e.element_type) for e in p.elements] == before
    assert [e.attributes for e in p.elements] == first
    assert "continuation_evidence" in STRUCTURE_KEYS


# --- stage 2: continuation ----------------------------------------------------------------------------------------
def linked(a_text, b_text, extra=None, b_page=1) -> Element:
    """Left column ends with a_text, right column starts with b_text (or page 2 starts with it)."""
    els = [el("L1", "L1 " + BODY, (50, 150, 287, 230)), el("L2", a_text, (50, 500, 287, 600))]
    if b_page == 1:
        els += [el("R1", b_text, (308, 150, 545, 230)), el("R2", "R2 " + BODY, (308, 240, 545, 320))]
    els += extra or []
    pages = [page(els)]
    if b_page == 2:
        pages.append(page([el("P2", b_text, (50, 60, 545, 120))], 2))
    run(*pages)
    return next(e for p in pages for e in p.elements if e.content == b_text)


def test_column_break_continuation_with_lower_case_start_and_evidence():
    b = linked("the approach is therefore highly desirable for", "improving LLM efficiency. " + BODY)
    assert (b.attributes["continues_from"], b.attributes["continuation_reason"]) == ("L2", "column_break")
    ev = b.attributes["continuation_evidence"]
    assert ev[0] == "no sentence-final punctuation" and ev[1] == "starts in lower case"
    assert ev[2].startswith("same label PARAGRAPH") and ev[3].startswith("column break: last block of the left")


def test_capital_start_is_accepted_only_after_a_function_word():
    b = linked("the approach is therefore highly desirable for", "LLM efficiency and lower cost. " + BODY)
    assert b.attributes["continuation_reason"] == "column_break"
    assert "'for'" in b.attributes["continuation_evidence"][1]
    b = linked("The encoder was trained on the corpus described in Section 2", "Images were rendered. " + BODY)
    assert "continues_from" not in b.attributes
    b = linked("Further results are listed in Appendix A", "Results improved on every task. " + BODY)
    assert "continues_from" not in b.attributes  # "A" is not the article "a"
    b = linked("the results of the", "Experiment results were consistent. " + BODY)
    assert "continues_from" not in b.attributes  # an ordinary capitalised word starts a new sentence
    b = linked("the model was evaluated on", "2024 data from every site. " + BODY)
    assert "a number" in b.attributes["continuation_evidence"][1]


def test_no_link_after_a_complete_sentence_or_into_a_list_item():
    b = linked("This paragraph ends with a full stop.", "pdfplumber read the text layer. " + BODY)
    assert "continues_from" not in b.attributes
    b = linked("the options considered were", "a) render the text as an image and encode it")
    assert "continues_from" not in b.attributes
    assert start_evidence("open end of", "i. first item of a list") is None
    assert start_evidence("open end of", "and the rest") == "starts in lower case"


def test_page_break_continuation():
    b = linked("In our experiments the ratio grows steadily with the", "length of the context. " + BODY, b_page=2)
    assert b.attributes["continuation_reason"] == "page_break"
    assert b.attributes["continuation_evidence"][3] == ("page break: last reading-flow block of page 1, "
                                                        "first of page 2")


def test_footnote_and_caption_interrupt_instead_of_ending_the_chain():
    note = el("F", "1 Code is available from the authors.", (50, 760, 287, 780), "FOOTNOTE", lines=1, font_size=7)
    b = linked("the approach is therefore highly desirable for", "improving LLM efficiency. " + BODY, [note])
    assert b.attributes["continuation_reason"] == "column_break"
    # same column: paragraph, caption, continuation below the caption
    els = [el("L1", "L1 " + BODY, (50, 150, 287, 230)), el("L2", "the samples were cooled and", (50, 240, 287, 300)),
           el("C", "Figure 1: Sampling sites.", (50, 420, 287, 432), "CAPTION", lines=1),
           el("L3", "analysed in the laboratory. " + BODY, (50, 440, 287, 520)),
           el("R1", "R1 " + BODY, (308, 150, 545, 230)), el("R2", "R2 " + BODY, (308, 240, 545, 320))]
    run(page(els))
    l3 = els[3].attributes
    assert l3["continuation_reason"] == "interrupted"
    assert l3["continuation_evidence"][3] == "same column, interrupted by CAPTION"


def test_three_columns_link_only_to_the_next_column():
    els = []
    for k, x0 in enumerate((40, 215, 390), 1):
        els += [el(f"C{k}a", f"C{k}a " + BODY, (x0, 150, x0 + 165, 260)),
                el(f"C{k}b", f"C{k}b " + BODY if k != 1 else "column one ends with an open phrase about the",
                   (x0, 270, x0 + 165, 380))]
    els[2] = el("C2a", "dissolved oxygen at every site. " + BODY, (215, 150, 380, 260))
    run(page(els))
    c2a = next(e for e in els if e.element_id == "C2a").attributes
    assert c2a["continues_from"] == "C1b" and c2a["continuation_reason"] == "column_break"
    assert "last block of the column_1 column, first block of the column_2 column" in c2a["continuation_evidence"][3]
