"""Label-preserving word-level perturbations (constrained EDA, Wei & Zou 2019).

The four operations and their rates are those of the original
``adversarial_generation.py``: deletion p=0.10, swap n=max(1, len//8),
insertion n=max(1, len//10), mixed = deletion p=0.08 followed by one swap.

Unconstrained EDA often destroyed the label of these short reviews: in the
first version of the perturbed test set, 6.1% of the perturbed sentences had
lost every word naming the labelled aspect or had lost the negation (e.g. the
deletion of "না" turns "... ভালো ছিল না" (was not good) into "... ভালো ছিল").
The operations are therefore constrained so that they cannot remove, add or
move label-bearing words:

  * deletion  removes only words from FUNCTION_WORDS, a fixed allow-list of
              label-neutral words (below);
  * insertion inserts a copy of such a word from the same sentence;
  * swap      exchanges two words of the same clause, and never moves a
              negation or a clause boundary (punctuation or a conjunction),
              so no opinion word can move into the clause of another aspect.

Every word that is not on the allow-list (aspect terms, opinion words,
downtoners, negations, anything unknown) is therefore protected by default.
Punctuation is split off before perturbing and re-attached afterwards, so
"খাবার চমৎকার ছিল।" can become "খাবার চমৎকার।" (copula dropped).

Every call takes an explicit ``random.Random`` instance, so the generated
datasets are exactly reproducible. Texts are expected in Unicode NFC
(data version 2, see ``fix_dataset.py``).
"""
import random
import unicodedata
from collections import Counter

METHODS = ("deletion", "swap", "insertion", "mixed")


def _nfc_set(words: str) -> frozenset:
    return frozenset(unicodedata.normalize("NFC", w) for w in words.split())


# Label-neutral words: copula and light verbs, pronouns, place and time
# context, visit context (with friends, first time, after reading reviews),
# and amplifiers. Amplifiers never change the class of the word they modify
# in this dataset (বেশ স্বাভাবিক and খুবই সাধারণ are neutral, like স্বাভাবিক
# and সাধারণ). Downtoners (একটু, কিছুটা) and emphatic negators (মোটেও,
# একদমই) are NOT listed.
FUNCTION_WORDS = _nfc_set("""
    ছিল লেগেছে হয়েছে হয় মনে করে করতে করেছে
    আমি আমরা আমাদের আমার এটি
    এখানে এখানকার সেখানে সেখানকার ওখানকার রেস্তোরাঁ রেস্টুরেন্ট
    অভিজ্ঞতায় সব মিলিয়ে
    গিয়েছিলাম গিয়েছি গেলাম এসেছি এসেছিলাম গিয়ে
    সন্ধ্যায় শুক্রবার রাশ আওয়ার নতুন প্রথমবার অনেকদিন পর
    বন্ধুদের পরিবারের সাথে রিভিউ দেখে বুকিং
    খুব খুবই বেশ অনেক অত্যন্ত
""")

# Negations: never deleted, inserted or moved. Words ending in -নি / -না
# (হয়নি, করিনি, ...) are treated as negations as well.
NEGATIONS = _nfc_set("না নয় নেই নি নাই")

# Conjunctions are clause boundaries: never deleted, inserted or moved, and
# swaps never cross them. So are punctuation marks and words ending in -লেও.
CONJUNCTIONS = _nfc_set("""
    এবং ও আর বা কিন্তু তবে তবু তবুও যদিও অথচ বরং তাই কারণ কারণে কারণেই
    হলেও সত্ত্বেও থাকলেও করলেও লাগলেও গেলেও পেলেও হওয়ায় থাকায় করায় হওয়ার
    যেমন তেমন তেমনই পাশাপাশি তাছাড়া এছাড়া এমনকি যা
""")

_PUNCT = frozenset(",।॥!?;:—–-.\"'()[]‘’“”…/")


def tokenize(text: str):
    """Whitespace tokens with trailing punctuation split off as own tokens."""
    toks = []
    for w in text.split():
        trail = ""
        while len(w) > 1 and w[-1] in _PUNCT:
            trail, w = w[-1] + trail, w[:-1]
        toks.append(w)
        if trail:
            toks.append(trail)
    return toks


def detokenize(toks) -> str:
    out = []
    for t in toks:
        if out and _is_punct(t):
            out[-1] += t
        else:
            out.append(t)
    return " ".join(out)


def _is_punct(tok: str) -> bool:
    return all(ch in _PUNCT for ch in tok)


def is_boundary(tok: str) -> bool:
    """Punctuation, a conjunction, or a word that still contains punctuation
    (e.g. পরিবেশ—উভয়ই)."""
    return (any(ch in _PUNCT for ch in tok) or tok in CONJUNCTIONS
            or tok.endswith(unicodedata.normalize("NFC", "লেও")))


def is_negation(tok: str) -> bool:
    return tok in NEGATIONS or tok.endswith("নি") or tok.endswith("না")


def is_function_word(tok: str) -> bool:
    return tok in FUNCTION_WORDS


def _clauses(toks):
    """Clause index of every token; boundary tokens get a unique negative id."""
    ids, c = [], 0
    for t in toks:
        if is_boundary(t):
            c += 1
            ids.append(-c)
            c += 1
        else:
            ids.append(c)
    return ids


def random_deletion(toks, p, rng: random.Random):
    out = []
    for i, t in enumerate(toks):
        before_punct = i + 1 < len(toks) and _is_punct(toks[i + 1])
        # a word in front of punctuation may only go if the punctuation can
        # attach to a preceding word ("চমৎকার ছিল।" -> "চমৎকার।")
        can_go = is_function_word(t) and (not before_punct or (out and not _is_punct(out[-1])))
        if can_go and rng.random() <= p:
            continue
        out.append(t)
    return out


def random_swap(toks, n, rng: random.Random):
    new = list(toks)
    for _ in range(n):
        clause = _clauses(new)
        movable = [i for i, t in enumerate(new) if clause[i] >= 0 and not is_negation(t)]
        pairs = [(i, j) for a, i in enumerate(movable) for j in movable[a + 1:]
                 if clause[i] == clause[j] and new[i] != new[j]]
        if not pairs:
            break
        i, j = rng.choice(pairs)
        new[i], new[j] = new[j], new[i]
    return new


def random_insertion(toks, n, rng: random.Random):
    new = list(toks)
    for _ in range(n):
        pool = [t for t in new if is_function_word(t)]
        if not pool:
            break
        last = len(new) - 1 if _is_punct(new[-1]) else len(new)   # keep final punctuation last
        new.insert(rng.randint(0, last), rng.choice(pool))
    return new


def perturb(text: str, method: str, rng: random.Random) -> str:
    toks = tokenize(text)
    n_words = len(text.split())
    if method == "deletion":
        out = random_deletion(toks, p=0.10, rng=rng)
    elif method == "swap":
        out = random_swap(toks, n=max(1, n_words // 8), rng=rng)
    elif method == "insertion":
        out = random_insertion(toks, n=max(1, n_words // 10), rng=rng)
    elif method == "mixed":
        out = random_swap(random_deletion(toks, p=0.08, rng=rng), n=1, rng=rng)
    else:
        raise ValueError(f"unknown method {method!r}")
    return detokenize(out)


def clause_signature(text: str):
    """Boundaries in order, plus the multiset of label-bearing (non-function)
    words of every clause. A label-preserving perturbation keeps it unchanged."""
    sig, cur = [], Counter()
    for t in tokenize(text):
        if is_boundary(t):
            sig += [tuple(sorted(cur.items())), t]
            cur = Counter()
        elif not is_function_word(t):
            cur[t] += 1
    return tuple(sig + [tuple(sorted(cur.items()))])


def perturb_distinct(text: str, method: str, rng: random.Random, avoid=(), max_tries: int = 50):
    """Return a perturbation that differs from ``text`` and from everything in
    ``avoid``; ``None`` if none is found (e.g. a review without function words
    cannot be perturbed by deletion)."""
    norm = " ".join(text.split())
    avoid = set(avoid)
    for _ in range(max_tries):
        cand = perturb(text, method, rng)
        if cand != norm and cand not in avoid:
            return cand
    return None
