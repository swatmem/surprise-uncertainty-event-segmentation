import os, sys

#from BP_by_block import BP_by_block

sys.path.append('.')
from Constants import *
from ButtonPress.graphing.BP_by_story import BP_by_story
from ButtonPress.graphing.BP_by_time import BP_by_time
from ButtonPress.graphing.Story_x_Block import BP_prop_table, plot_heatmap
from ButtonPress.graphing.BP_by_block_normalized import BP_by_block

def run_graphing():
    """
    Runs the graphing process for button press data.

    This function generates various plots and visualizations based on button press data.
    It takes into account parameters such as data paths, save paths, index paths, and formatting options.
    """
    data_path = OFFLINE_SEG_DATA_PATH
    save_path = PLOT_PATH
    index_path = OFFLINE_EXP_INDEX_PATH
    order_path = OFFLINE_EXP_ORDER_PATH
    transcript_path = TRANSCRIPT_PATH
    sub_start = OFFLINE_SUB_START
    sub_end = OFFLINE_SUB_END
    exclude = OFFLINE_EXP_EXCLUDE
    fmt = "pdf"

    print(f"\nGraphing Button Press for sub {sub_start} to {sub_end} (excluding{exclude})")

    BP_by_time(
        sub_start,
        sub_end,
        exclude,
        data_path,
        os.path.join(save_path, "BP_T"),
        order_path,
        fmt=fmt,
    )
    BP_by_story(
        sub_start,
        sub_end,
        exclude,
        order_path,
        index_path,
        data_path,
        os.path.join(save_path, "BP_counts"),
        fmt=fmt,
    )
    df = BP_prop_table(
        sub_start,
        sub_end,
        exclude,
        order_path,
        index_path,
        data_path,
        os.path.join(save_path, "BP_counts"),
        transcript_path,
        fmt=fmt,
    )
    BP_by_block(
        sub_start,
        sub_end,
        exclude,
        data_path,
        os.path.join(save_path, "BP_counts"),
        fmt=fmt,
    )
    plot_heatmap(
        df,
        os.path.join(save_path, "BP_counts"),
        fmt=fmt,
    )
    


if __name__ == "__main__":
    run_graphing()
