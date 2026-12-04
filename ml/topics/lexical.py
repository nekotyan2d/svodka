"""Match topic mentions with explicit contextual evidence."""
from functools import lru_cache

import ml.worker
from pymorphy3 import MorphAnalyzer

from .bootstrap import normalized_title


def direct_topics(title, aliases):
    headline = f" {normalized_title(title)} "
    direct = {}
    for alias, topic_id in sorted(aliases.items(), key=lambda item: (-len(item[0]), item[0])):
        if f" {alias} " in headline and not any(f" {alias} " in f" {value} " for value in direct.values()):
            direct.setdefault(topic_id, alias)
    return direct


class TopicMatcher:
    def __init__(self, registry, aliases):
        self.aliases = aliases
        self.morph = MorphAnalyzer()
        self.lemma = lru_cache(maxsize=32_768)(self._lemma)
        self.rules = [
            (topic["id"], [(term, self.normalize(term)) for term in rule["mention"]],
             [(term, self.normalize(term)) for term in rule["context"]])
            for topic in registry["topics"] for rule in topic.get("lexical_rules", ())
        ]
        self.parents = {}
        for relation in registry["relations"]:
            if relation["type"] == "IS_A":
                self.parents.setdefault(relation["from"], set()).add(relation["to"])

    def _lemma(self, word):
        return self.morph.parse(word)[0].normal_form.replace("ё", "е")

    def normalize(self, text):
        return " " + " ".join(self.lemma(word) for word in normalized_title(text).split()) + " "

    def __call__(self, title, description):
        direct = direct_topics(title, self.aliases)
        if self.rules:
            headline, excerpt = self.normalize(title), self.normalize(description[:350])
            for topic_id, mentions, contexts in self.rules:
                if topic_id in direct:
                    continue
                found = next(((mention, context) for mention, left in mentions for context, right in contexts
                              if left != right and ((left in headline and (right in headline or right in excerpt))
                                                   or (left in excerpt and right in headline))), None)
                if found:
                    direct[topic_id] = "context: " + " + ".join(found)
        broader = set()
        pending = [parent for topic_id in direct for parent in self.parents.get(topic_id, ())]
        while pending:
            parent = pending.pop()
            if parent not in broader:
                broader.add(parent)
                pending.extend(self.parents.get(parent, ()))
        return {key: evidence for key, evidence in direct.items() if key not in broader}
