"""Build Fig6C_PC.xlsx, the lag-CRP data split by principal-component score.

For each narrative, the BPP boundary events are median-split on their score for
one principal component. Each participant's recall transitions are then
tallied by lag (-10..+10, plus <-10 and >10), counting a transition toward the
Low or High curve according to the PC score of the event recalled *to*. Each
row is one participant's normalized lag distribution, matching
`calc_recall_lags_by_pems` in Semantics/Preliminary/lag_analysis.py.

Inputs:
    revision/Fig5D_Alt.csv                         - supplies the narrative of
                                                     each boundary event (row order)
    revision/Fig5D_Alt_PrincipalComponentSpace.csv - PC scores, one row per
                                                     Fig5D_Alt.csv row, columns
                                                     PC1, PC2, PC3 in that order

Output: revision/Fig6C_PC.xlsx with 12 sheets named
"<PC> <Low|High> <AnyOrder|InOrder>". Each sheet has one row per participant
and columns <-10, -10..10, >10, the same layout as the published file. Rows line up across all sheets of
the same recall type; a participant with no transitions into a group has NaN throughout that row.

This replaces the PC path of _Figure_gen/exp_comp_Fig_6.py on ms-figure, which
sliced the PC file with the stale NUM_STORY_EVENTS counts. Here the per-story
slices come from the narrative column of Fig5D_Alt.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)

from Constants import ALL_STORIES
from Semantics.Preliminary.lag_analysis import calc_recall_lags_by_pems
from Semantics.topic_model.subject_event_recall import get_all_sub_events

HERE = os.path.dirname(os.path.abspath(__file__))
FIG5D_PATH = os.path.join(HERE, "Fig5D_Alt.csv")
PC_PATH = os.path.join(HERE, "Fig5D_Alt_PrincipalComponentSpace.csv")
OUT_PATH = os.path.join(HERE, "Fig6C_PC.xlsx")

LAG_RANGE = 10
PCS = ["PC1", "PC2", "PC3"]
# Sheet label -> get_all_sub_events version.
EXPS = {"AnyOrder": "anyorder", "InOrder": "inorder"}
COLUMNS = ["<-10"] + [f"{i}" for i in range(-LAG_RANGE, LAG_RANGE + 1)] + [">10"]


def story_label(story: str) -> str:
    """'Scenario_49' -> 'Scenario 49'."""
    return story.replace("_", " ")


def load_pc_scores() -> dict[str, np.ndarray]:
    """PC scores per story, shape (n_events, 3), in Fig5D_Alt.csv row order."""
    fig5d = pd.read_csv(FIG5D_PATH)
    pcs = pd.read_csv(PC_PATH).iloc[:, :3].to_numpy()
    assert len(pcs) == len(fig5d), (
        f"{PC_PATH} has {len(pcs)} rows but {FIG5D_PATH} has {len(fig5d)}"
    )
    return {
        story: pcs[(fig5d["narrative"] == story_label(story)).to_numpy()]
        for story in ALL_STORIES
    }


def lag_split(scores: dict[str, np.ndarray], pc_index: int, version: str):
    """Stacked Low and High lag distributions over all participants and stories."""
    low, high = [], []
    for story in ALL_STORIES:
        pem = scores[story][:, pc_index]
        med = np.median(pem)
        for sub_events in get_all_sub_events(story, version):
            assert np.max(sub_events) < len(pem), (
                f"{story}: recall references event {np.max(sub_events)} "
                f"but only {len(pem)} PC scores"
            )
            lo, hi = calc_recall_lags_by_pems(sub_events, pem, med, LAG_RANGE)
            low.append(lo)
            high.append(hi)
    return np.array(low), np.array(high)


def main():
    scores = load_pc_scores()
    with pd.ExcelWriter(OUT_PATH) as writer:
        for k, pc in enumerate(PCS):
            for exp, version in EXPS.items():
                low, high = lag_split(scores, k, version)
                for group, lags in [("Low", low), ("High", high)]:
                    sheet = f"{pc} {group} {exp}"
                    # A participant with no transitions into this group has an all-NaN row (0/0). Write it as
                    # "NaN" rather than blank cells, or trailing blank rows are dropped when the sheet is read and
                    # the sheets no longer have the same participant rows.
                    pd.DataFrame(lags, columns=COLUMNS).to_excel(writer, sheet_name=sheet, index=False, na_rep="NaN")
                    print(f"  {sheet}: {lags.shape[0]} participants")
    print(f"{OUT_PATH}")


if __name__ == "__main__":
    main()
