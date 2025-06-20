# extract_entities.py
# Extract PERSON, DATE, ORG, GPE, and EVENT entities

import spacy
from spacy.tokens import Span
from spacy.matcher import DependencyMatcher
from spacy.pipeline import EntityRuler

nlp = spacy.load("en_core_web_sm", disable=["textcat"])

ruler = EntityRuler(nlp, overwrite_ents=False)
ruler.add_patterns([
    {"label": "TASK", "pattern": [{"LEMMA": {"IN": ["submit", "finish", "send", "email", "write", "call", "review"]}}, {"POS": {"IN": ["NOUN", "PROPN"]}, "OP": "+"}]},
])
nlp.add_pipe(ruler, before="ner")

matcher = DependencyMatcher(nlp.vocab)

matcher.add("SELF_FACT", [[
    {"RIGHT_ID": "self", "RIGHT_ATTRS": {"LOWER": {"IN": ["i", "me", "my"]}}},
    {"LEFT_ID": "self", "REL_OP": ">", "RIGHT_ID": "verb", "RIGHT_ATTRS": {"POS": "VERB"}},
    {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "thing", "RIGHT_ATTRS": {"ENT_TYPE": {"IN": ["TASK", "EVENT"]}}}
]])

def extract_entities(text):
    doc = nlp(text)
    facts = []

    for match_id, (self_i, verb_i, thing_i) in matcher(doc):
        sentence = doc[self_i].sent
        dates = [ent.text for ent in sentence.ents if ent.label_ == "DATE"]
        places = [ent.text for ent in sentence.ents if ent.label_ == "GPE"]

        facts.append({
            "who": "speaker",
            "action": doc[thing_i].text,
            "verb": doc[verb_i].lemma_,
            "date": dates[0] if dates else None,
            "place": places[0] if places else None
        })
    return facts