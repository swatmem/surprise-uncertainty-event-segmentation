import os, sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns # type: ignore
import pickle
from scipy.spatial.distance import cdist # type: ignore
import matplotlib.patches as patches

sys.path.append('.')
from Constants import TOPIC_MODEL_PATH, ALL_STORIES, ONLINE_EXP_VERSIONS

cmap = plt.cm.bone_r # type: ignore
EDGECOLOR = '#FFF9AE'

def visualize_story_topic_model(story: str):
    """
    Visualizations of the events with the topic model.
    """
    
    print(f'Visualizing topic model result for {story}...')
    
    sns.set_context('paper')
    
    fig, axarr = plt.subplots(2,5)
    (
        (a, b, c, g, i), 
        (d, e, f, h, j)
    ) = axarr
    fig.set_size_inches(10, 5)
    fig.suptitle(story)
    
    with open(os.path.join(TOPIC_MODEL_PATH, story, f'story_model.pkl'), 'rb') as file:
        story_model, _, _ = pickle.load(file)
    
    # story model
    sns.heatmap(story_model, 
            xticklabels=20, 
            yticklabels=500, 
            vmin=0, 
            vmax=1, 
            cmap=cmap,
            cbar=False,
            ax=a)
    a.set_title('Story topic\nproportions')
    a.set_ylabel('Sentences')
    a.set_xlabel('Topic')
    for spine in a.spines.values():
        spine.set_visible(True)
    
    # story correlation matrix
    corrmat = np.corrcoef(story_model)
    sns.heatmap(corrmat, 
            xticklabels=20, 
            yticklabels=20, 
            vmin=0, 
            vmax=1, 
            cmap=cmap,
            cbar=False,
            ax=b)
    b.set_title('Story\ncorrelation matrix')
    b.set_ylabel('Sentences')
    b.set_xlabel('Sentences')
    for spine in b.spines.values():
        spine.set_visible(True)
        
    with open(os.path.join(TOPIC_MODEL_PATH, story, f'story_events.pkl'), 'rb') as file:
        story_events, _ = pickle.load(file)
    
    # story events
    sns.heatmap(story_events,
                xticklabels=20, 
                yticklabels=10, 
                vmin=0, 
                vmax=1, 
                cmap=cmap, 
                cbar=False, 
                ax=c)
    c.set_title('Story events')
    c.set_ylabel('Story event')
    c.set_xlabel('Topic')
    for spine in c.spines.values():
        spine.set_visible(True)

    c.hlines(range(story_events.shape[0]), *c.get_xlim(), linewidth=.25)
    
    with open(os.path.join(TOPIC_MODEL_PATH, story, f'recall_models.pkl'), 'rb') as file:
        recall_models = pickle.load(file)
    
    subject_no = 15
    key = ONLINE_EXP_VERSIONS[0]
    sub_recall_model = recall_models[key][subject_no]
    
    # recall model
    sns.heatmap(sub_recall_model, 
                xticklabels=20, 
                yticklabels=50, 
                vmin=0, 
                vmax=1, 
                cmap=cmap, 
                cbar=False, 
                ax=d)
    d.set_title('Sub recall\ntopic proportions')
    d.set_ylabel('Recall Sentences')
    d.set_xlabel('Topic')
    for spine in d.spines.values():
        spine.set_visible(True)

    d.collections[0].remove()
    d.imshow(sub_recall_model, aspect='auto', cmap=cmap)
    
    sub_recall_corrmat = np.corrcoef(sub_recall_model)
    
    # recall correlation matrix
    sns.heatmap(sub_recall_corrmat, 
                xticklabels=50, 
                yticklabels=50, 
                vmin=0, 
                vmax=1, 
                cmap=cmap, 
                cbar=False, 
                ax=e)
    e.set_title('Sub recall\ncorrelation matrix')
    e.set_ylabel('Recall Sentences')
    e.set_xlabel('Recall Sentences')
    for spine in e.spines.values():
        spine.set_visible(True)
        
    with open(os.path.join(TOPIC_MODEL_PATH, story, f'recall_events.pkl'), 'rb') as file:
        recall_events, _ = pickle.load(file)
    
    sub_recall_events = recall_events[key][subject_no]
    print([len(recall_events[k]) for k in recall_events])
        
    # recall events
    sns.heatmap(sub_recall_events, 
                xticklabels=20, 
                yticklabels=10, 
                vmin=0, 
                vmax=1, 
                cmap=cmap, 
                cbar=False, 
                ax=f)
    f.set_title('Sub recall events')
    f.set_ylabel('Recall event')
    f.set_xlabel('Topic')
    for spine in f.spines.values():
        spine.set_visible(True)

    f.hlines(range(sub_recall_events.shape[0]), *f.get_xlim(), linewidth=.25)

    
    # story-recall correlation matrix
    sub_bpp_matchmat = 1 - cdist(story_events, sub_recall_events, 'correlation')
    
    sns.heatmap(sub_bpp_matchmat, 
                xticklabels=10, 
                yticklabels=10, 
                vmin=0, 
                vmax=1, 
                cmap=cmap, 
                cbar=False, 
                ax=i)
    i.set_title('Sub story-recall events\ncorrelation matrix')
    i.set_ylabel('Story event')
    i.set_xlabel('Recall event')
    for spine in i.spines.values():
        spine.set_visible(True)

    i.hlines(range(story_events.shape[0]), *i.get_xlim(), linewidth=.25)
    i.vlines(range(sub_recall_events.shape[0]), *i.get_ylim(), linewidth=.25)
    bounds = np.argmax(sub_bpp_matchmat, axis=0)
    for ii, bound in enumerate(bounds):
        rect = patches.Rectangle((ii, bound), 
                                1, 1, 
                                linewidth=1, 
                                edgecolor=EDGECOLOR, 
                                facecolor='none', 
                                zorder=2)
        i.add_patch(rect)
    
    with open(os.path.join(TOPIC_MODEL_PATH, story, f'avg_story_recall.pkl'), 'rb') as file:
        avg_recall_events = pickle.load(file)
    
    # avg_matchmat = 1 - cdist(story_events, avg_recall_events, 'correlation')
    
    # # average story recall correlation matrix
    # sns.heatmap(avg_matchmat, 
    #                 xticklabels=10, 
    #                 yticklabels=10, 
    #                 vmin=0, 
    #                 vmax=1, 
    #                 cmap=cmap, 
    #                 cbar=False, 
    #                 ax=h)
    # h.set_title('Avg story-recall events\ncorrelation matrix')
    # h.set_ylabel('Story event')
    # h.set_xlabel('Recall event')
    # for spine in h.spines.values():
    #     spine.set_visible(True)

    # h.hlines(range(avg_matchmat.shape[0]), *h.get_xlim(), linewidth=.25)
    # h.vlines(range(avg_matchmat.shape[1]), *h.get_ylim(), linewidth=.25)
    # bounds = np.argmax(avg_matchmat, axis=0)
    # for ii, bound in enumerate(bounds):
    #     rect = patches.Rectangle((ii, bound), 
    #                             1, 1, 
    #                             linewidth=1, 
    #                             edgecolor=EDGECOLOR, 
    #                             facecolor='none', 
    #                             zorder=2)
    #     h.add_patch(rect)
    
    with open(os.path.join(TOPIC_MODEL_PATH, story, f'bpp_events.pkl'), 'rb') as file:
        bpp_events, _ = pickle.load(file)
    
    # BPP events
    sns.heatmap(bpp_events,
                xticklabels=20, 
                yticklabels=10, 
                vmin=0, 
                vmax=1, 
                cmap=cmap, 
                cbar=False, 
                ax=g)
    g.set_title('BPP events')
    g.set_ylabel('BPP event')
    g.set_xlabel('Topic')
    for spine in g.spines.values():
        spine.set_visible(True)

    g.hlines(range(bpp_events.shape[0]), *g.get_xlim(), linewidth=.25)
    
    # BPP & story correlation matrix
    bpp_matchmat = 1 - cdist(story_events, bpp_events, 'correlation')
    
    sns.heatmap(bpp_matchmat, 
                xticklabels=10, 
                yticklabels=10, 
                vmin=0, 
                vmax=1, 
                cmap=cmap, 
                cbar=False, 
                ax=h)
    h.set_title('Story-BPP events\ncorrelation matrix')
    h.set_ylabel('Story event')
    h.set_xlabel('BPP event')
    for spine in h.spines.values():
        spine.set_visible(True)

    h.hlines(range(story_events.shape[0]), *h.get_xlim(), linewidth=.25)
    h.vlines(range(bpp_events.shape[0]), *h.get_ylim(), linewidth=.25)
    bounds = np.argmax(bpp_matchmat, axis=0)
    for ii, bound in enumerate(bounds):
        rect = patches.Rectangle((ii, bound), 
                                1, 1, 
                                linewidth=1, 
                                edgecolor=EDGECOLOR, 
                                facecolor='none', 
                                zorder=2)
        h.add_patch(rect)

        
    # story-recall correlation matrix
    sub_bpp_matchmat = 1 - cdist(bpp_events, sub_recall_events, 'correlation')
    
    sns.heatmap(sub_bpp_matchmat, 
                xticklabels=10, 
                yticklabels=10, 
                vmin=0, 
                vmax=1, 
                cmap=cmap, 
                cbar=False, 
                ax=j)
    j.set_title('Sub BPP-recall events\ncorrelation matrix')
    j.set_ylabel('BPP event')
    j.set_xlabel('Recall event')
    for spine in j.spines.values():
        spine.set_visible(True)

    j.hlines(range(story_events.shape[0]), *j.get_xlim(), linewidth=.25)
    j.vlines(range(sub_recall_events.shape[0]), *j.get_ylim(), linewidth=.25)
    bounds = np.argmax(sub_bpp_matchmat, axis=0)
    for ii, bound in enumerate(bounds):
        rect = patches.Rectangle((ii, bound), 
                                1, 1, 
                                linewidth=1, 
                                edgecolor=EDGECOLOR, 
                                facecolor='none', 
                                zorder=2)
        j.add_patch(rect)

    # add labels
    labels = 'ABCDEFGHIJ'
    for ax, l in zip([a, b, c, d, e, f, i, j, g, h], labels):
        ax.text(-.15, 1.07, 
                l, 
                horizontalalignment='center', 
                transform=ax.transAxes, 
                fontsize=12)
        
    plt.subplots_adjust(wspace=.45, hspace=.75)
    plt.tight_layout()
    plt.savefig(os.path.join(TOPIC_MODEL_PATH, story, f'result_figure.png'), dpi=500)

if __name__ == '__main__':
    all_stories = ALL_STORIES
    for story in all_stories:
        visualize_story_topic_model(story)
    plt.show()