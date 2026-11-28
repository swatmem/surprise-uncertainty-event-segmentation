"""Do event boundaries occur at proper nouns?

Reviewer question: are the event boundaries at proper nouns? The per-token measures
tables (TOKEN_MEASURES_PATH) are uppercase, which removes the main cue for proper
nouns, so part of speech is tagged with spaCy (en_core_web_sm) on the
mixed-case preprocessed transcripts (TRANSCRIPT_PATH) and aligned back to the
tokens word by word (difflib on letters and apostrophes; every token aligns).
A transcript word counts as a proper noun if any spaCy token inside it is PROPN.

Because boundaries cluster at sentence ends (revision/boundary_sentence_position),
a raw comparison of proper-noun rates could reflect position rather than the word
itself. The script therefore reports:

  1. the proper-noun rate among boundary tokens vs all tokens (Fisher exact test);
  2. a logistic regression of boundary on proper noun, controlling for sentence-final
     word, sentence-first word, relative position in the sentence, and narrative;
  3. the same comparison restricted to sentence-final words;
  4. a one-word lag window (the boundary token or the word before it), since a press
     can land just after the word that triggered it;
  5. first vs later mentions of each proper noun, a proxy for a new entity entering.

Outputs (this folder):
    token_pos.csv  - every token with its POS, entity label, sentence position and
                     first-mention flag
    results.csv    - the comparisons above
"""
import os
import re
import difflib
import sys

import numpy as np
import pandas as pd
import spacy
import statsmodels.formula.api as smf
from scipy.stats import fisher_exact

HERE = os.path.dirname(os.path.abspath(__file__))
REVISION = os.path.dirname(HERE)
ROOT = os.path.dirname(REVISION)
sys.path.append(ROOT)
os.chdir(ROOT)  # Constants.py opens files relative to the repository root
from Constants import ALL_STORIES, TOKEN_MEASURES_PATH, TRANSCRIPT_PATH

WORD_SPLIT = r"[^\s\-—–]+"  # transcript words, split on whitespace and dashes like the token tables


def _norm(word: str) -> str:
    """Uppercase letters and apostrophes only, the form both word lists are compared in."""
    return re.sub(r"[^A-Z']", '', word.upper())


def tag_transcript(nlp, story: str) -> pd.DataFrame:
    """
    Tag one mixed-case transcript and reduce spaCy's tokens to transcript words.

    Returns:
        pd.DataFrame: One row per transcript word: normalised form, whether it is a
            proper noun, its POS (first non-punctuation spaCy token) and entity label.
    """
    with open(os.path.join(TRANSCRIPT_PATH, f'{story}-preprocessed.txt'), encoding='utf-8',
              errors='replace') as f:
        text = f.read()
    doc = nlp(text)
    rows = []
    for m in re.finditer(WORD_SPLIT, text):
        span = doc.char_span(m.start(), m.end(), alignment_mode='expand')
        toks = [t for t in (span or []) if not t.is_punct]
        if not toks or not _norm(m.group()):
            continue
        propn = [t for t in toks if t.pos_ == 'PROPN']
        rows.append({'norm': _norm(m.group()), 'surface': m.group(),
                     'is_propn': bool(propn), 'pos': toks[0].pos_,
                     'ent_type': (propn[0] if propn else toks[0]).ent_type_ or ''})
    return pd.DataFrame(rows)


def load_tagged_tokens() -> pd.DataFrame:
    """Token tables for the five narratives, with POS aligned from the transcripts."""
    nlp = spacy.load('en_core_web_sm')
    out = []
    for story in ALL_STORIES:
        tok = pd.read_csv(os.path.join(TOKEN_MEASURES_PATH, f'{story}.csv'))
        tagged = tag_transcript(nlp, story)
        a, b = tok['word'].map(_norm).tolist(), tagged['norm'].tolist()
        match = np.full(len(tok), -1)
        for blk in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
            match[blk.a:blk.a + blk.size] = np.arange(blk.b, blk.b + blk.size)
        assert (match >= 0).all(), f'{story}: {(match < 0).sum()} tokens did not align'
        tok[['surface', 'is_propn', 'pos', 'ent_type']] = \
            tagged.iloc[match][['surface', 'is_propn', 'pos', 'ent_type']].to_numpy()
        out.append(tok)
    tokens = pd.concat(out, ignore_index=True)
    tokens['is_propn'] = tokens['is_propn'].astype(bool)

    # Position in the sentence.
    g = tokens.groupby(['narrative', 'sentence_index'])
    tokens['pos_in_sent'] = g.cumcount()
    tokens['sent_len'] = g['word'].transform('size')
    tokens['rel_pos'] = tokens['pos_in_sent'] / (tokens['sent_len'] - 1).clip(lower=1)
    tokens['is_final'] = tokens['pos_in_sent'] == tokens['sent_len'] - 1
    tokens['is_first'] = tokens['pos_in_sent'] == 0

    # Proper noun on this token or the one before it (a press can lag the word by one).
    prev = tokens.groupby('narrative')['is_propn'].shift(1, fill_value=False).astype(bool)
    tokens['propn_or_prev'] = tokens['is_propn'] | prev

    # First mention of each proper noun within its narrative.
    tokens['first_mention'] = False
    pn = tokens['is_propn']
    tokens.loc[pn, 'first_mention'] = ~tokens[pn].duplicated(['narrative', 'word'])
    tokens['event_boundary'] = tokens['event_boundary'].astype(int)
    return tokens


def rate_comparison(tokens: pd.DataFrame, flag: str, subset: pd.Series | None = None,
                    label: str = '') -> dict:
    """Rate of `flag` among boundary vs non-boundary tokens, with a Fisher exact test."""
    d = tokens if subset is None else tokens[subset]
    b = d['event_boundary'] == 1
    table = [[int((d[flag] & b).sum()), int((~d[flag] & b).sum())],
             [int((d[flag] & ~b).sum()), int((~d[flag] & ~b).sum())]]
    odds, p = fisher_exact(table)
    return {'comparison': label or flag, 'n_boundary': int(b.sum()), 'n_other': int((~b).sum()),
            'rate_boundary': d.loc[b, flag].mean(), 'rate_other': d.loc[~b, flag].mean(),
            'odds_ratio': odds, 'p': p}


def main() -> None:
    """Tag, align, compare, and save."""
    tokens = load_tagged_tokens()
    bnd = tokens[tokens.event_boundary == 1]
    print(f'{len(tokens)} tokens, {len(bnd)} boundaries, '
          f'{int(tokens.is_propn.sum())} proper-noun tokens ({tokens.is_propn.mean():.1%})')

    rows = [
        rate_comparison(tokens, 'is_propn', label='proper noun: boundary vs all other tokens'),
        rate_comparison(tokens, 'is_propn', tokens['is_final'],
                        label='proper noun: among sentence-final words only'),
        rate_comparison(tokens, 'propn_or_prev',
                        label='proper noun on the token or the word before it'),
    ]
    first = tokens[tokens.is_propn]
    rows.append(rate_comparison(first, 'first_mention',
                                label='first mention: among proper-noun tokens'))
    res = pd.DataFrame(rows)

    fit = smf.logit('event_boundary ~ is_propn + is_final + is_first + rel_pos + C(narrative)',
                    tokens.assign(**{c: tokens[c].astype(int) for c in ['is_propn', 'is_final', 'is_first']})
                    ).fit(disp=False)
    term = 'is_propn'
    ci = fit.conf_int().loc[term]
    res = pd.concat([res, pd.DataFrame([{
        'comparison': 'proper noun: logistic regression, controlling for position and narrative',
        'n_boundary': len(bnd), 'n_other': len(tokens) - len(bnd),
        'odds_ratio': float(np.exp(fit.params[term])), 'p': float(fit.pvalues[term]),
        'or_ci_low': float(np.exp(ci[0])), 'or_ci_high': float(np.exp(ci[1])),
    }])], ignore_index=True)

    pd.set_option('display.width', 200)
    print('\n' + res.round(4).to_string(index=False))
    print('\nposition controls in the regression:')
    print(pd.DataFrame({'OR': np.exp(fit.params), 'p': fit.pvalues}).loc[
        ['is_final', 'is_first', 'rel_pos']].round(4).to_string())

    print('\nproper-noun boundary tokens:')
    print(bnd.loc[bnd.is_propn, ['narrative', 'surface', 'ent_type', 'is_final', 'first_mention']]
          .to_string(index=False))
    print('\nper narrative:')
    print(tokens.groupby('narrative').apply(lambda d: pd.Series({
        'boundaries': int(d.event_boundary.sum()),
        'propn_at_boundary': int((d.is_propn & (d.event_boundary == 1)).sum()),
        'rate_boundary': d.loc[d.event_boundary == 1, 'is_propn'].mean(),
        'rate_all': d.is_propn.mean()})).round(3).to_string())

    keep = ['narrative', 'sentence_index', 'pos_in_sent', 'sent_len', 'rel_pos', 'is_first',
            'is_final', 'word', 'surface', 'pos', 'is_propn', 'ent_type', 'first_mention',
            'propn_or_prev', 'event_boundary', 'surprisal', 'entropy', 'bayesian_surprise']
    tokens[keep].to_csv(os.path.join(HERE, 'token_pos.csv'), index=False)
    res.to_csv(os.path.join(HERE, 'results.csv'), index=False)
    print(f'\nsaved token_pos.csv and results.csv in {HERE}')


if __name__ == '__main__':
    main()
