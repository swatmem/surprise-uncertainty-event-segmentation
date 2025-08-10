import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from data_util import get_name_func, get_order
import seaborn as sns

sys.path.append('.')
from Constants import (
    OFFLINE_EXP_ORDER_PATH,
    OFFLINE_EXP_INDEX_PATH,
    OFFLINE_SEG_DATA_PATH,
    PLOT_PATH,
    TRANSCRIPT_PATH,
    OFFLINE_SUB_START,
    OFFLINE_SUB_END,
    OFFLINE_EXP_EXCLUDE,
    ALL_STORIES
)


def BP_prop_table(
    sub_start: int,
    sub_end: int,
    exclude: list,
    order_path: str,
    index_path: str,
    data_path: str,
    save_path: str,
    transcript_path: str,
    fmt: str = "pdf",
    fig_num: int = 0
) -> pd.DataFrame:
    """
    Generate a Button Press Proportion table for a set of participants and their trial data.

    Args:
        sub_start (int): The starting participant number.
        sub_end (int): The ending participant number (inclusive).
        exclude (list): A list of participant numbers to exclude from analysis.
        order_path (str): Path to the order file containing the order of stories for participants.
        index_path (str): Path to the index file with story names and their corresponding indices.
        data_path (str): Path to the directory containing participant trial data CSV files.
        save_path (str): Path to save the result csv.
        transcript_path (str): Path to the directory containing story transcripts.
        fmt (str, optional): The format of the saved plots. Defaults to 'png'.
        fig_num (int, optional): The starting figure number. Defaults to 0.

    Returns:
        pd.DataFrame: A DataFrame containing the Button Press Proportion table.
    """

    print("Generating Button Press Percentage by Story and Block...")

    order = get_order(order_path)
    to_name = get_name_func(index_path)

    # Process and concatenate dataframes
    dataframes_list = [pd.read_csv(os.path.join(data_path, f"sub-{sub:03}", f"{sub:03}_segmentation_data.csv"))
                       .query("Trial != 0")
                       .drop(["Unnamed: 3", "begin_time", "Time"], axis=1)
                       .assign(Participant=sub)
                       for sub in range(sub_start, sub_end + 1) if sub not in exclude]

    resulting_dataframe = pd.concat(dataframes_list, ignore_index=True)

    # print(resulting_dataframe)
    # Group the DataFrame by 'Participant' and 'Trial', and count the occurrences
    grouped_data = (
        resulting_dataframe.groupby(["Participant", "Trial"])
        .size()
        .reset_index(name="Count")
    )
    grouped_data["Count"] = grouped_data["Count"] - 1
    # print(grouped_data)

    participant_story_mapping = {}

    for participant in range(sub_start, sub_end + 1):
        for trial in range(1, 5):
            story_order = order[participant - 1][trial - 1]
            story_name = to_name(story_order)
            participant_story_mapping[(participant, trial)] = story_name

    # Map participant and trial numbers to story names in the 'grouped' DataFrame
    grouped_data["Story"] = grouped_data.apply(
        lambda row: participant_story_mapping[(row["Participant"], row["Trial"])],
        axis=1,
    )
    # print(grouped_data)

    # Define the list of story names without the "-preprocessed" part
    story_names = ALL_STORIES

    # Create a dictionary to store word counts
    word_counts = {}

    # Loop through the story names to read word counts from text files
    for story_name in story_names:
        # Construct the file path to read the word count
        transcript_file = os.path.join(
            transcript_path, f"{story_name}-preprocessed.txt"
        )
        # Read the word count from the file
        with open(transcript_file, "r") as file:
            word_count = len(file.read().split())
        # Store the word count in the dictionary
        word_counts[story_name] = word_count
        # Map story names to word counts in the 'grouped' DataFrame
        grouped_data["Word_Count"] = grouped_data["Story"].map(word_counts)

    grouped_data["Button_Press_Proportion"] = (
        grouped_data["Count"] / grouped_data["Word_Count"]
    )

    # Display the modified DataFrame
    # print(grouped_data)

    # Create a new DataFrame with trial numbers as the row index
    result_df = pd.DataFrame(index=range(1, 5))

    # Iterate through the participants and fill in the Button_Press_Proportions in the new DataFrame
    for story_name in story_names:
        # Create a filter for rows with the current story name
        filter_story = grouped_data["Story"] == story_name
        # Calculate the mean Button_Press_Proportion for each trial for this story
        story_proportions = (
            grouped_data[filter_story]
            .groupby("Trial")["Button_Press_Proportion"]
            .mean()
        )
        # Fill in the values in the new DataFrame
        result_df[story_name] = story_proportions

    # Fill any missing values with 0
    result_df = result_df.fillna(0)

    # Display the new DataFrame
    # print(result_df)
    result_df.to_csv(os.path.join(save_path, "story_block.csv")) #index=False

    print("done")

    return result_df

def plot_heatmap(
    df, 
    save_path,
    show: bool = True,
    fmt: str = "pdf"):
    plt.figure(figsize=(10, 8))
    sns.heatmap(df, annot=True, cmap='coolwarm', cbar_kws={'label': 'Button Press Percentage'})

    plt.title('Button Press Percentage Heatmap')
    plt.ylabel('Block Number')
    # Rotate the x-axis labels
    plt.xticks(rotation=25, ha='right')  # 'ha' is short for horizontalalignment

    plt.savefig(os.path.join(save_path, f"BP_story_block.{fmt}"))
    if show:
        plt.show()

'''
def plot_3d_heatmap_histogram(df, cmap='coolwarm'):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Extract data for plotting
    x_labels = df.columns[1:]  # Assuming first column is not a data column
    y_values = df.index
    z_values = df.values[:, 1:].astype(float)  # Exclude the first column

    # Normalize z_values for color mapping
    norm = plt.Normalize(z_values.min(), z_values.max())

    # Create meshgrid for 3D bar plot
    x, y = np.meshgrid(range(len(x_labels)), y_values)

    # Plot each bar individually with color based on its value
    for i in range(len(x.ravel())):
        ax.bar3d(x.ravel()[i], y.ravel()[i], 0, 0.8, 0.8, z_values.ravel()[i], 
                 color=plt.cm.get_cmap(cmap)(norm(z_values.ravel()[i])))

    # Set axis labels and ticks
    ax.set_xlabel('Stories')
    ax.set_ylabel('Trial Numbers')
    ax.set_zlabel('Button Press Proportion')
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=45)
    ax.set_yticks(y_values)

    # Add colorbar
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array(z_values)
    plt.colorbar(mappable, ax=ax, shrink=0.5, aspect=5)

    plt.show()
'''

 
if __name__ == "__main__":
    order_path = OFFLINE_EXP_ORDER_PATH
    index_path = OFFLINE_EXP_INDEX_PATH
    data_path = OFFLINE_SEG_DATA_PATH
    save_path = os.path.join(PLOT_PATH, "BP_counts")
    transcript_path = TRANSCRIPT_PATH

    exclude = OFFLINE_EXP_EXCLUDE
    df = BP_prop_table(
        OFFLINE_SUB_START, OFFLINE_SUB_END, exclude, order_path, index_path, data_path, save_path, transcript_path
    )
    #plot_3d_heatmap_histogram(df)
    plot_heatmap(df,save_path)


