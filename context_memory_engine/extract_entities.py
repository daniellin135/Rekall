from __future__ import annotations
from typing import Dict, Any, List
import spacy
from spacy.matcher import Matcher

nlp = spacy.load("en_core_web_sm", disable=["textcat"])

matcher = Matcher(nlp.vocab)
matcher.add(
    "NAME_INTRO",
    [
        [{"LOWER": "my"}, {"LOWER": "name"}, {"LOWER": "is"}, {"ENT_TYPE": "PERSON"}],
        [{"LOWER": {"IN": ["i","i’m","im","i'm"]}}, {"LEMMA": "be"}, {"ENT_TYPE": "PERSON"}],
    ],
)
matcher.add(
    "REL_INTRO",
    [
        [{"LOWER": {"IN": ["i","i’m","im","i'm"]}}, {"LEMMA": "be"}, {"LOWER": "your"},
         {"POS": "NOUN", "OP": "+"}],
    ],
)

TASK_VERBS = {"submit","finish","send","email","write","call","review"}

def _extract_tasks(doc) -> List[Dict[str, str]]:
    tasks = []
    for tok in doc:
        if tok.lemma_ in TASK_VERBS and tok.dep_ == "ROOT":
            obj = next((c for c in tok.children if c.dep_ in ("dobj","attr","pobj")), None)
            if obj:
                tasks.append({"verb": tok.lemma_, "action": obj.text})
    return tasks

def extract_entities(text):
    doc = nlp(text)
    out = {}

    # identity
    for m_id, start, end in matcher(doc):
        label = nlp.vocab.strings[m_id]
        span  = doc[start:end]
        if label == "NAME_INTRO":
            for ent in span.ents:
                if ent.label_ == "PERSON":
                    out.setdefault("identity", {})["name"] = ent.text
        elif label == "REL_INTRO":
            out.setdefault("identity", {})["relationship"] = span[-1].text

    # tasks
    tasks = _extract_tasks(doc)
    if tasks:
        out["tasks"] = tasks

    return out
