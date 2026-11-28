"""Pair each participant's recall events with the narrative event they were matched to.

Reviewer point: were recall event identification and coding verified? This writes the
model's recall-event to story-event assignments in readable form so a subset can be checked
by human coders and examples can be shown in the paper.

Pipeline being exposed (unchanged): each recall is split into sentences and 5-sentence
sliding windows (recall_models.pkl), segmented into events by an HMM (recall_events.pkl),
and each recall event is assigned to the BPP story event (bpp_events.pkl) with the highest
topic correlation (subject_event_recall.get_sub_events).

Participant alignment: fit_recall_models skips participants whose HMM fit fails, so the
lists in recall_events.pkl are shorter than recall_models.pkl and cannot be paired with
participants by position. Each saved event set is matched back to the recall model it was
averaged from (event rows must equal the window means over the saved event times). The
recall_models order is checked against the raw recall text by window count.

Text: recall window row r covers sentences r-4..r (topic_model.parse_window), so sentence s
belongs to the recall event containing row s + RECALL_WINDOW // 2, the window centred on it.
Story event k spans sentences [starts[k], starts[k+1]) with starts = [0] + BPP boundaries.

Output: one workbook per story, one sheet per participant (sheet name = Prolific ID), plus
an Index sheet. Run from the GPredicT root (Constants.py reads relative paths).
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from scipy.spatial.distance import cdist

sys.path.append(".")
from Constants import ALL_STORIES, ONLINE_EXP_VERSIONS, RECALL_WINDOW, TOPIC_MODEL_PATH
from Semantics.recall_data_utils import load_recall_data_by_story
from Semantics.topic_model.topic_model import extract_story_sentences, parse_sentences

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "recall_pairs")
FONT = "Arial"
COLUMNS = ["Recall event", "Narrative event", "Narrative", "Version", "Recall event #", "Narrative event #", "Topic correlation", "Note"]
WIDTHS = [70, 90, 22, 11, 15, 18, 17, 40]


def align_events_to_models(models: list[np.ndarray], events: list[np.ndarray], times: list) -> list[int]:
    """Index into `models` for each saved event set (order is preserved, failures skipped)."""
    out, i = [], 0
    for ev, tm in zip(events, times):
        while True:
            m = models[i]
            ok = tm[-1][1] < m.shape[0] and np.allclose(
                np.array([m[s:e + 1].mean(0) for s, e in tm]), ev, atol=1e-8
            )
            i += 1
            if ok:
                out.append(i - 1)
                break
            if i >= len(models):
                raise RuntimeError("could not align recall events to recall models")
    return out


def story_event_text(story: str, boundaries: np.ndarray) -> list[str]:
    sents = extract_story_sentences(story)
    starts = [0] + sorted(int(b) for b in boundaries)
    ends = starts[1:] + [len(sents)]
    return [" ".join(sents[s:e]) for s, e in zip(starts, ends)]


def recall_event_text(recall: str, times: list, n_rows: int) -> list[str]:
    sents = parse_sentences(recall)
    assert len(sents) + RECALL_WINDOW - 1 == n_rows, "recall text does not match its window count"
    off = RECALL_WINDOW // 2
    groups = [[] for _ in times]
    for s, sent in enumerate(sents):
        row = s + off
        k = next(k for k, (a, b) in enumerate(times) if a <= row <= b)
        groups[k].append(sent)
    out = []
    for k, g in enumerate(groups):
        if g:
            out.append((" ".join(g), ""))
        else:  # edge event: fall back to every sentence its windows cover
            a, b = times[k]
            lo, hi = max(0, a - RECALL_WINDOW + 1), min(b, len(sents) - 1)
            out.append((" ".join(sents[lo:hi + 1]), "edge event: no centred sentence, shows all sentences its windows cover"))
    return out


def build_story(story: str) -> tuple[list[tuple[str, pd.DataFrame]], list[dict]]:
    bpp_events, boundaries = pickle.load(open(os.path.join(TOPIC_MODEL_PATH, story, "bpp_events.pkl"), "rb"))
    models = pickle.load(open(os.path.join(TOPIC_MODEL_PATH, story, "recall_models.pkl"), "rb"))
    events, times = pickle.load(open(os.path.join(TOPIC_MODEL_PATH, story, "recall_events.pkl"), "rb"))
    story_text = story_event_text(story, boundaries)
    assert len(story_text) == bpp_events.shape[0]

    sheets, index = [], []
    for version in ONLINE_EXP_VERSIONS:
        recalls = load_recall_data_by_story(story, load_version=version).reset_index(drop=True)
        assert len(recalls) == len(models[version])
        for p in range(len(recalls)):  # recall_models order must follow the raw recall order
            assert len(parse_sentences(recalls.loc[p, "recall"])) + RECALL_WINDOW - 1 == models[version][p].shape[0]
        which = align_events_to_models(models[version], events[version], times[version])
        aligned = dict(zip(which, range(len(which))))

        for p, row in recalls.iterrows():
            pid = str(row["participant"])
            if p not in aligned:
                index.append({"Participant": pid, "Version": version, "Recall events": 0,
                              "Note": "HMM segmentation failed; not in the event analyses"})
                continue
            j = aligned[p]
            corr = 1 - cdist(bpp_events, events[version][j], "correlation")
            match = np.argmax(corr, axis=0)
            rtext, rnote = zip(*recall_event_text(row["recall"], times[version][j], models[version][p].shape[0]))
            df = pd.DataFrame({
                COLUMNS[0]: rtext,
                COLUMNS[1]: [story_text[m] for m in match],
                COLUMNS[2]: story,
                COLUMNS[3]: version,
                COLUMNS[4]: np.arange(1, len(match) + 1),
                COLUMNS[5]: match + 1,
                COLUMNS[6]: corr[match, np.arange(len(match))].round(3),
                COLUMNS[7]: rnote,
            })
            name = pid[:31]
            if any(n == name for n, _ in sheets):
                name = f"{pid[:26]}_{version[:4]}"
            sheets.append((name, df))
            index.append({"Participant": pid, "Version": version, "Recall events": len(df),
                          "Note": "",
                          "Sheet": name})
    return sheets, index


def write_workbook(path: str, story: str, sheets: list[tuple[str, pd.DataFrame]], index: list[dict]) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Index"
    notes = [
        f"Narrative: {story}. One sheet per participant (sheet name = Prolific ID).",
        "Recall event: the participant's recall sentences grouped into one HMM event (topic model).",
        "Narrative event: the story event (between BPP boundaries) with the highest topic correlation to that recall event.",
        "Topic correlation: Pearson r between the two topic vectors; this is the value the assignment maximised.",
        "Recall sentence s is placed in the event holding the 5-sentence window centred on it. Events made only of the partial windows at the start or end of a recall have no centred sentence; they show all sentences their windows cover and are flagged in Note.",
    ]
    for r, n in enumerate(notes, 1):
        ws.cell(r, 1, n).font = Font(name=FONT, italic=True)
    hdr = ["Participant", "Sheet", "Version", "Recall events", "Note"]
    start = len(notes) + 2
    for c, h in enumerate(hdr, 1):
        ws.cell(start, c, h).font = Font(name=FONT, bold=True)
    for r, rec in enumerate(index, start + 1):
        for c, h in enumerate(hdr, 1):
            ws.cell(r, c, rec.get(h, "")).font = Font(name=FONT)
    for col, w in zip("ABCDE", [28, 28, 11, 14, 60]):
        ws.column_dimensions[col].width = w

    wrap = Alignment(wrap_text=True, vertical="top")
    for name, df in sheets:
        ws = wb.create_sheet(name)
        for c, h in enumerate(COLUMNS, 1):
            ws.cell(1, c, h).font = Font(name=FONT, bold=True)
        for r, vals in enumerate(df.itertuples(index=False), 2):
            for c, v in enumerate(vals, 1):
                cell = ws.cell(r, c, v.item() if hasattr(v, "item") else v)
                cell.font = Font(name=FONT)
                cell.alignment = wrap
        for i, w in enumerate(WIDTHS):
            ws.column_dimensions[chr(65 + i)].width = w
        ws.freeze_panes = "A2"
    wb.save(path)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    for story in ALL_STORIES:
        sheets, index = build_story(story)
        path = os.path.join(OUT_DIR, f"{story}_recall_event_pairs.xlsx")
        write_workbook(path, story, sheets, index)
        n_fail = sum(1 for r in index if r["Recall events"] == 0)
        print(f"{story}: {len(sheets)} participant sheets, {n_fail} without events -> {path}")
