"""BRPE of each story analyzed separately: the 5 GPredicT stories and Pieman.

Output (plots/, as .png and .pdf): pieman_brpe_by_story
"""
from common import ALL_STORIES, SHIFT, collect, group, label, plot_grid


def main():
    data = collect()
    panels = []
    for story in list(ALL_STORIES) + ["Pieman"]:
        d = data[story]
        rows = group([s["idx"] for s in d["subs"]], d["meas"])
        panels.append((f"{label(story)}\n({d['n_words']} words, N={len(rows)})", rows))
    plot_grid(panels, f"BRPE (TSI drift {SHIFT}), mean ± SEM across participants, each story analyzed separately",
              "pieman_brpe_by_story")


if __name__ == "__main__":
    main()
