"""Pieman's real press pattern (205 participants) placed on the middle 955-word chunk of each GPredicT story.

Each Pieman participant's pressed word positions are applied to the chunk's measures
(mean taken over the chunk), so the curves differ from Pieman's only in the text.
Pieman with its own presses is the last column.

Output (plots/, as .png and .pdf): pieman_pieman_presses_on_gpredict
"""
from common import ALL_STORIES, CHUNK, collect, group, label, plot_grid

YLIMS = [(-0.12, 0.14), (-0.12, 0.14), (-0.13, 0.16)]


def main():
    data = collect()
    pm = [s["idx"][(s["idx"] >= 0) & (s["idx"] < CHUNK)] for s in data["Pieman"]["subs"]]
    panels = []
    for story in ALL_STORIES:
        a = (data[story]["n_words"] - CHUNK) // 2
        rows = group([i + a for i in pm], data[story]["meas"], a, a + CHUNK)
        panels.append((f"{story}, words {a}-{a + CHUNK - 1}\nwith Pieman's presses", rows))
    panels.append(("Pieman\n(real presses)", group(pm, data["Pieman"]["meas"], 0, CHUNK)))
    plot_grid(panels, "Pieman's real press pattern (205 participants) placed on a 955-word chunk of each GPredicT story, mean ± SEM",
              "pieman_pieman_presses_on_gpredict", YLIMS)


if __name__ == "__main__":
    main()
