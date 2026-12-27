#!/usr/bin/env python3
"""
Code-Mixing Index (CMI) Analysis Pipeline for Hinglish and Taglish Test Sets
=============================================================================
Reproducible CPU-compatible pipeline to:
  1. Inspect Hinglish and Taglish sentiment test splits without modifying originals.
  2. Perform word-level tokenization suited to romanized code-mixed social text.
  3. Run confidence-based token-level Language Identification (LID) with an
     explicit Unknown category:
       - Hinglish: LinCE-trained mBERT token classifier
         (`sagorsarker/codeswitch-hineng-lid-lince`) + Devanagari script rule
         + confidence gating.
       - Taglish: Hybrid lexical-morphological-contextual LID combining
         `wordfreq` ('en' vs 'fil'), `lingua-language-detector` (English vs Tagalog),
         a Tagalog closed-class/SMS shorthand lexicon, an intra-word Taglish
         hybrid detector, a Philippine named-entity/shared-particle filter, and
         local-context disambiguation for bilingual homographs.
  4. Compute sentence-level CMI = 100 * (H_max - H_other) / N (with N >= 2).
  5. Compute descriptive statistics, Mann-Whitney U test, effect sizes, and
     seeded bootstrap 95% CIs (B = 10,000, seed = 42).
  6. Merge sentence-level CMI with model predictions (`sealion_zeroshot`,
     `llama31_zeroshot`, and LoRA models) and evaluate CMI-performance
     associations with confounder-adjusted logistic regressions.
  7. Export reproducible CSVs, 100-sentence validation samples per dataset, and
     publication-ready figures.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import emoji
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import torch
from lingua import Language, LanguageDetectorBuilder
from scipy import stats
from transformers import AutoModelForTokenClassification, AutoTokenizer
from wordfreq import zipf_frequency

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
N_BOOT = 10_000
HINGLISH_MODEL_ID = "sagorsarker/codeswitch-hineng-lid-lince"
HINGLISH_CONF_THRESHOLD = 0.60
TAGLISH_CONF_THRESHOLD = 0.62

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data_splits"
RESULTS_DIR = PROJECT_ROOT / "results"
OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"

DIR_CHARS = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2066\u2067\u2068\u2069\ufeff"), None)
EDGE_PUNCT = set(".,!?;:\"'()[]{}<>~`…•|/\\-+=*&^%$#@“”‘’—–_")

# ---------------------------------------------------------------------------
# Taglish Lexical & Morphological Resources
# ---------------------------------------------------------------------------
# Closed-class Tagalog function words, pronouns, particles, and common SMS shorthand
# (excluding bilingual homographs handled separately via local context).
TAGALOG_CLOSED_CLASS = {
    "ang", "ng", "nang", "sa", "si", "ni", "kay", "kina", "sina", "mga",
    "ako", "ikaw", "ka", "siya", "sya", "kami", "tayo", "kayo", "sila",
    "ko", "mo", "niya", "nya", "namin", "natin", "niyo", "nyo", "nila",
    "akin", "iyo", "kaniya", "kanya", "amin", "atin", "inyo", "kanila",
    "ito", "iyan", "iyon", "yung", "ung", "yun", "etong", "itong", "yang", "yong",
    "nito", "niyan", "niyon", "dito", "diyan", "doon", "dun", "dto", "riyan", "roon",
    "na", "pa", "ba", "po", "opo", "ho", "oho", "nga", "naman", "nmn",
    "lang", "lng", "din", "rin", "daw", "raw", "yata", "pala", "kasi", "kc",
    "pero", "kaso", "kaya", "dahil", "kundi", "kung", "kapag", "pag", "habang",
    "bago", "tapos", "kahit", "pati", "tsaka", "saka", "ay", "oo",
    "hindi", "di", "hinde", "wala", "wlng", "walang", "meron", "mayroon",
    "huwag", "wag", "pwede", "pde", "pweds",
    "para", "tungkol", "mula", "hanggang", "laban", "bukod", "maliban",
    "napaka", "mas", "pinaka", "sobra", "sobrang", "grabe", "talaga", "tlga",
    "mismo", "lamang", "agad", "muna", "ulit", "palagi", "lagi", "minsan",
    "ngayon", "kanina", "knina", "kahapon", "bukas", "mamaya", "kailan",
    "sino", "ano", "saan", "paano", "bakit", "ilan", "magkano", "alin",
    "nag", "mag", "pag", "kua", "kuya", "ate", "salamat", "ganda", "maganda",
    "pangit", "sayang", "ayos", "sige", "cguro", "siguro", "dlwa", "dalawa",
    "tska", "anu", "san", "bat", "bkit", "kelan", "panu", "pano",
    "pwdeng", "pwedeng", "pwde", "pwede",
    "nang", "masyado", "masyadong", "sobrang", "halos", "medyo", "konti", "kaonti",
}

# Bilingual homographs occurring productively in both English and Tagalog.
TAGLISH_HOMOGRAPHS = {"to", "at", "may", "man", "no", "in", "an", "o", "e"}

# Shared discourse / interjection tokens & abbreviations treated as language-neutral Unknown.
SHARED_DISCOURSE_TOKENS = {
    "ok", "okay", "oks", "haha", "hahaha", "hahahaha", "hehe", "hehehe",
    "hihi", "hihihi", "huhu", "huhuhu", "lol", "lmao", "omg", "wtf", "btw",
    "fyi", "vs", "etc", "ps", "amen", "wow", "ayy", "uhm", "umm", "hmm",
    "hmmm", "tsk", "ha", "eh", "ah", "oh", "y", "s", "d", "n", "m", "p", "q", "l", "k",
}

# Frequent Philippine proper nouns, politicians, brands, and places in TagaSenti
# so English headlines/reviews mentioning local entities are not mislabeled Tagalog.
PHILIPPINE_NAMED_ENTITIES = {
    "binay", "duterte", "poe", "roxas", "aquino", "pnoy", "noynoy", "marcos",
    "bongbong", "robredo", "leni", "mar", "grace", "chiz", "escudero",
    "trillanes", "cayetano", "santiago", "miriam", "pacquiao", "manny", "bato",
    "panelo", "sotto", "lacson", "jejomar", "allan", "alan", "seneres", "señeres",
    "gma", "gmanews", "abscbn", "abs-cbn", "tv5", "rappler", "inquirer",
    "philstar", "cnn", "bbc", "dzmm", "dzbb",
    "shopee", "shoppe", "lazada", "grab", "foodpanda", "jollibee", "mcdo",
    "gcash", "paymaya", "maya", "bdo", "bpi", "metrobank",
    "manila", "makati", "cebu", "davao", "mandaluyong", "quezon", "pasig",
    "taguig", "bgc", "mindanao", "luzon", "visayas", "philippines", "pilipinas",
    "pinoy", "pinay", "filipino", "tagalog", "cebuano", "bisaya", "iloilo",
    "lbc", "ninjavan", "xpost", "dhl", "fedex", "jnt", "flash", "huawei",
    "samsung", "apple", "xiaomi", "oppo", "vivo", "lenovo", "asus", "acer",
    "vp", "sc", "comelec", "pcos", "nbi", "dilg", "doh", "deped", "ched",
    "malacanang", "malacañang", "edsa", "pnp", "afp",
}

# Tagalog verbal/nominal affixes that productively attach to English stems in Taglish.
TAGALOG_HYBRID_HYPHEN_PREFIXES = {
    "nag", "mag", "pag", "i", "ma", "na", "in", "pa", "pang", "pinag",
    "naka", "maka", "nare", "nagre", "naki", "maki", "made", "ika", "ipa",
}
TAGALOG_HYBRID_UNHYPHEN_PREFIXES = (
    "nagcha", "nagre", "nare", "nagpa", "nakaka", "makaka", "pinag",
    "nag", "mag", "pang", "na", "ma", "in", "ni", "om", "um", "i",
)


# ---------------------------------------------------------------------------
# 1. Data Loading (including robust zero-shot CSV parser)
# ---------------------------------------------------------------------------
def load_zero_shot_prediction_csv(path: Path) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Robustly parse exported zero-shot prediction CSVs (reusing logic from
    `stats testing/zeroshot_significance_analysis.py` to handle trailing commas,
    GBK/UTF-8 mojibake comma-merges in Hinglish, and unclosed quotes in Taglish).
    """
    records = []
    stats_log = {"mojibake_merged_comma": 0, "missing_id_rows": 0}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    if not lines:
        raise ValueError(f"Empty prediction file: {path}")

    for row_idx, raw_line in enumerate(lines[1:]):
        core = raw_line.rstrip(",")
        parts = core.rsplit(",", 4)
        if len(parts) != 5:
            raise ValueError(f"{path} line {row_idx + 2}: expected 5 tail fields, got {parts}")
        prefix, pred_s, s_neg_s, s_neu_s, s_pos_s = parts
        m = re.search(r"(?:,|([^\d]))([012])$", prefix)
        if not m:
            raise ValueError(f"{path} line {row_idx + 2}: cannot parse gold from {prefix[-40:]!r}")
        gold = int(m.group(2))
        if prefix[m.start()] == ",":
            id_and_text = prefix[: m.start()]
        else:
            id_and_text = prefix[: m.end() - 1]
            stats_log["mojibake_merged_comma"] += 1
        id_match = re.match(r"^(\d+),(.*)$", id_and_text)
        if id_match:
            item_id = int(id_match.group(1))
            text = id_match.group(2)
        else:
            item_id = row_idx + 1
            text = id_and_text
            stats_log["missing_id_rows"] += 1
        records.append({
            "row_idx": row_idx,
            "pred_id": item_id,
            "pred_text_raw": text,
            "gold": gold,
            "pred": int(pred_s),
            "score_negative": float(s_neg_s),
            "score_neutral": float(s_neu_s),
            "score_positive": float(s_pos_s),
        })
    return pd.DataFrame(records), stats_log


def load_clean_prediction_csv(path: Path) -> pd.DataFrame:
    """Load clean LoRA prediction CSVs (exact text + label columns)."""
    df = pd.read_csv(path)
    df["row_idx"] = np.arange(len(df))
    df["pred_id"] = df["row_idx"] + 1
    return df.rename(columns={"label": "gold", "text": "pred_text_raw"})


def inspect_test_dataset(path: Path, name: str) -> pd.DataFrame:
    """Inspect and return unmodified test DataFrame with canonical sentence_id."""
    df = pd.read_csv(path)
    print(f"\n[Dataset Inspection: {name}]")
    print(f"  Path:          {path}")
    print(f"  Shape:         {df.shape}")
    print(f"  Columns:       {list(df.columns)}")
    print(f"  Null counts:   {df.isnull().sum().to_dict()}")
    print(f"  Unique texts:  {df['text'].nunique()}")
    print(f"  Label counts:  {df['label'].value_counts().sort_index().to_dict()}")
    print(f"  Lang column:   {df['lang'].value_counts().to_dict()}")
    out = df.copy()
    out.insert(0, "row_idx", np.arange(len(out)))
    out.insert(1, "pred_id", np.arange(1, len(out) + 1))
    out.insert(2, "sentence_id", [f"{name}_test_{i+1:04d}" for i in range(len(out))])
    return out


# ---------------------------------------------------------------------------
# 2. Word-Level Tokenization for Romanized Code-Mixed Text
# ---------------------------------------------------------------------------
def strip_edge_punct_and_emoji(tok: str) -> str:
    """Strip outer punctuation, directional isolates, and edge emojis."""
    t = tok.translate(DIR_CHARS)
    while t and (t[0] in EDGE_PUNCT or emoji.is_emoji(t[0])):
        t = t[1:]
    while t and (t[-1] in EDGE_PUNCT or emoji.is_emoji(t[-1])):
        t = t[:-1]
    return t


def is_emoticon(tok: str) -> bool:
    return bool(re.fullmatch(r"[:;=8xX][-~oO']?[)D(\]/\\pPoO3*]+|-_+-|\^_+\^|<3+", tok))


def contains_devanagari(tok: str) -> bool:
    return any("\u0900" <= ch <= "\u097F" for ch in tok)


def tokenize_sentence(text: str) -> List[Dict[str, str]]:
    """
    Tokenize a sentence starting from whitespace splitting, separating
    punctuation, and tagging language-independent spans (RT, URL, MENTION,
    PUNCT, EMOJI, EMOTICON, NUMBER, ALPHANUM, SYMBOL) vs lexical WORD tokens.
    Preserves original raw tokens and lexical surface forms.
    """
    raw_tokens = str(text).split()
    n = len(raw_tokens)
    tokens: List[Dict[str, str]] = []
    i = 0
    while i < n:
        raw = raw_tokens[i]
        cleaned_dir = raw.translate(DIR_CHARS)
        low = cleaned_dir.lower()

        # 1. Retweet marker
        if cleaned_dir == "RT" and (i == 0 or (i + 1 < n and raw_tokens[i + 1].translate(DIR_CHARS).startswith("@"))):
            tokens.append({"raw": raw, "lexical": "", "kind": "RT_MARKER"})
            i += 1
            continue

        # 2. Spaced Twitter URLs (SentiMix artifact: https // t . co / <hash> or truncated)
        if low in {"http", "https"} and i + 1 < n and raw_tokens[i + 1].translate(DIR_CHARS) in {"//", ":"}:
            j = i + 1
            while j < n and j <= i + 7:
                t_j = raw_tokens[j].translate(DIR_CHARS)
                if t_j in {"//", ":", ".", "/", "…"} or t_j.lower() in {"t", "co", "tco"}:
                    j += 1
                elif j > i + 2 and raw_tokens[j - 1].translate(DIR_CHARS) == "/" and re.fullmatch(r"[A-Za-z0-9_-]+", t_j):
                    j += 1
                    break
                else:
                    break
            for k in range(i, j):
                tokens.append({"raw": raw_tokens[k], "lexical": "", "kind": "URL"})
            i = j
            continue

        # Standard URL
        if re.match(r"^(https?://|www\.|t\.co/)", low):
            tokens.append({"raw": raw, "lexical": "", "kind": "URL"})
            i += 1
            continue

        # 3. Twitter @mentions (unspaced @user or SentiMix spaced "@ user _ name")
        if cleaned_dir.startswith("@") and len(cleaned_dir) > 1 and cleaned_dir != "@_":
            tokens.append({"raw": raw, "lexical": "", "kind": "MENTION"})
            i += 1
            while i + 1 < n and raw_tokens[i] == "_" and re.fullmatch(r"[A-Za-z0-9_]+", raw_tokens[i + 1].translate(DIR_CHARS)):
                tokens.append({"raw": raw_tokens[i], "lexical": "", "kind": "MENTION"})
                tokens.append({"raw": raw_tokens[i + 1], "lexical": "", "kind": "MENTION"})
                i += 2
            if i < n and raw_tokens[i] == "_":
                tokens.append({"raw": raw_tokens[i], "lexical": "", "kind": "MENTION"})
                i += 1
            continue

        if cleaned_dir in {"@", "@_"}:
            tokens.append({"raw": raw, "lexical": "", "kind": "MENTION"})
            i += 1
            if i < n and re.fullmatch(r"[A-Za-z0-9_]+", raw_tokens[i].translate(DIR_CHARS)):
                tokens.append({"raw": raw_tokens[i], "lexical": "", "kind": "MENTION"})
                i += 1
                while i + 1 < n and raw_tokens[i] == "_" and re.fullmatch(r"[A-Za-z0-9_]+", raw_tokens[i + 1].translate(DIR_CHARS)):
                    tokens.append({"raw": raw_tokens[i], "lexical": "", "kind": "MENTION"})
                    tokens.append({"raw": raw_tokens[i + 1], "lexical": "", "kind": "MENTION"})
                    i += 2
                if i < n and raw_tokens[i] == "_":
                    tokens.append({"raw": raw_tokens[i], "lexical": "", "kind": "MENTION"})
                    i += 1
            continue

        # 4. ASCII Emoticons
        if is_emoticon(cleaned_dir):
            tokens.append({"raw": raw, "lexical": "", "kind": "EMOTICON"})
            i += 1
            continue

        # 5. Pure emoji
        no_emoji = emoji.replace_emoji(cleaned_dir, replace="").strip()
        if not no_emoji:
            tokens.append({"raw": raw, "lexical": "", "kind": "EMOJI"})
            i += 1
            continue

        # 6. Strip outer punctuation & edge emojis
        core = strip_edge_punct_and_emoji(no_emoji)
        if not core:
            tokens.append({"raw": raw, "lexical": "", "kind": "PUNCT"})
            i += 1
            continue

        # Preserve lexical identity; only unify curly apostrophe to ASCII apostrophe
        core_norm = core.replace("’", "'").replace("‘", "'")

        # Numbers / dates / times
        if re.fullmatch(r"[\d.,:/-]+", core_norm):
            tokens.append({"raw": raw, "lexical": "", "kind": "NUMBER"})
            i += 1
            continue

        # Alphanumeric counts/codes containing digits (e.g. 3days, P100, 1st, 76-anyos)
        if re.search(r"\d", core_norm):
            tokens.append({"raw": raw, "lexical": "", "kind": "ALPHANUM"})
            i += 1
            continue

        # Must contain at least one alphabetic letter
        if not any(ch.isalpha() for ch in core_norm):
            tokens.append({"raw": raw, "lexical": "", "kind": "SYMBOL"})
            i += 1
            continue

        # Slash-separated words (e.g., good/bad)
        if "/" in core_norm and all(any(c.isalpha() for c in p) for p in core_norm.split("/") if p):
            for sub in core_norm.split("/"):
                sub_c = strip_edge_punct_and_emoji(sub)
                if sub_c and any(c.isalpha() for c in sub_c):
                    tokens.append({"raw": raw, "lexical": sub_c, "kind": "WORD"})
            i += 1
            continue

        tokens.append({"raw": raw, "lexical": core_norm, "kind": "WORD"})
        i += 1

    return tokens


# ---------------------------------------------------------------------------
# 3. Token-Level Language Identification (LID)
# ---------------------------------------------------------------------------
class HinglishLID:
    """
    Context-aware token-level LID for Hinglish using LinCE-trained mBERT
    (`sagorsarker/codeswitch-hineng-lid-lince`), plus Devanagari script support
    and explicit confidence gating into Unknown.
    """

    def __init__(self, model_id: str = HINGLISH_MODEL_ID, conf_threshold: float = HINGLISH_CONF_THRESHOLD):
        self.model_id = model_id
        self.conf_threshold = conf_threshold
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        self.model = AutoModelForTokenClassification.from_pretrained(model_id, local_files_only=True).eval()

    def tag_sentence(self, tokens: List[Dict[str, str]]) -> List[Dict[str, object]]:
        """
        Build clean context word list for the transformer (collapsing MENTION spans
        to '@user' and omitting URL/RT_MARKER tokens so noisy hashes do not perturb
        contextual predictions), then map predictions back to WORD tokens.
        """
        ctx_words: List[str] = []
        ctx_to_tok_idx: List[Optional[int]] = []

        idx = 0
        while idx < len(tokens):
            tk = tokens[idx]
            kind = tk["kind"]
            if kind == "MENTION":
                # Collapse contiguous MENTION tokens into a single '@user' context token
                ctx_words.append("@user")
                ctx_to_tok_idx.append(None)
                while idx < len(tokens) and tokens[idx]["kind"] == "MENTION":
                    idx += 1
                continue
            elif kind in {"URL", "RT_MARKER"}:
                idx += 1
                continue
            elif kind == "WORD":
                ctx_words.append(tk["lexical"])
                ctx_to_tok_idx.append(idx)
            else:
                # Keep punctuation / numbers in context for natural sentence boundaries
                ctx_words.append(tk["raw"])
                ctx_to_tok_idx.append(None)
            idx += 1

        word_preds: Dict[int, Tuple[str, float, str]] = {}
        if ctx_words:
            enc = self.tokenizer(
                ctx_words,
                is_split_into_words=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = self.model(**enc).logits[0]
                probs = torch.softmax(logits, dim=-1)
                confs, pred_ids = probs.max(dim=-1)

            seen_wid = set()
            for pos, wid in enumerate(enc.word_ids()):
                if wid is None or wid in seen_wid:
                    continue
                seen_wid.add(wid)
                tok_idx = ctx_to_tok_idx[wid]
                if tok_idx is None:
                    continue
                raw_lbl = self.model.config.id2label[int(pred_ids[pos])]
                conf = float(confs[pos])
                tok_surface = tokens[tok_idx]["lexical"]

                if contains_devanagari(tok_surface):
                    word_preds[tok_idx] = ("Hindi", 1.0, "devanagari_script")
                elif raw_lbl == "en" and conf >= self.conf_threshold:
                    word_preds[tok_idx] = ("English", conf, "lince_en")
                elif raw_lbl == "hin" and conf >= self.conf_threshold:
                    word_preds[tok_idx] = ("Hindi", conf, "lince_hin")
                else:
                    sub = f"lince_{raw_lbl}" if raw_lbl not in {"en", "hin"} else f"lowconf_{raw_lbl}"
                    word_preds[tok_idx] = ("Unknown", conf, sub)

        annotated: List[Dict[str, object]] = []
        for idx, tk in enumerate(tokens):
            if tk["kind"] == "WORD":
                lang, conf, sub = word_preds.get(idx, ("Unknown", 0.0, "truncated_oov"))
                annotated.append({**tk, "lang": lang, "conf": round(conf, 4), "sublabel": sub})
            else:
                annotated.append({**tk, "lang": "EXCLUDED", "conf": np.nan, "sublabel": tk["kind"]})
        return annotated


class TaglishLID:
    """
    Hybrid Lexical-Morphological-Contextual token-level LID for Taglish.
    Combines:
      1. Philippine named-entity & shared discourse-particle filtering -> Unknown.
      2. Intra-word Tagalog-English hybrid detection (e.g., nag-react, inopen, iship) -> Unknown.
      3. Closed-class Tagalog / SMS shorthand lexicon -> Tagalog.
      4. `wordfreq` ('en' vs 'fil') Zipf frequency differential + `lingua`
         (English vs Tagalog) character n-gram confidence.
      5. Local context window [-2, +2] disambiguation for bilingual homographs
         (`to`, `at`, `may`, `man`, `no`, `in`, `an`, `o`, `e`).
    """

    def __init__(self, conf_threshold: float = TAGLISH_CONF_THRESHOLD):
        self.conf_threshold = conf_threshold
        self.detector = LanguageDetectorBuilder.from_languages(
            Language.ENGLISH, Language.TAGALOG
        ).build()

    @staticmethod
    def _is_hybrid_taglish(w: str) -> bool:
        if "-" in w:
            p0, p1 = w.split("-", 1)
            if p1 and (p0 in TAGALOG_HYBRID_HYPHEN_PREFIXES or p0.startswith(("nag", "mag", "nare", "made"))):
                ze = zipf_frequency(p1, "en")
                zf = zipf_frequency(p1, "fil")
                if ze >= 3.0 and ze > zf:
                    return True
        # Unhyphenated Tagalog affix + English stem (when full word is not standard English)
        if zipf_frequency(w, "en") == 0.0:
            for pref in TAGALOG_HYBRID_UNHYPHEN_PREFIXES:
                if w.startswith(pref) and len(w) - len(pref) >= 3:
                    stem = w[len(pref):]
                    ze = zipf_frequency(stem, "en")
                    zf = zipf_frequency(stem, "fil")
                    if ze >= 3.3 and ze >= zf:
                        return True
        return False

    def _classify_lexical_pass1(self, surface: str) -> Tuple[str, float, str]:
        w = surface.lower()
        if w in SHARED_DISCOURSE_TOKENS:
            return "Unknown", 0.50, "shared_particle"
        if w in PHILIPPINE_NAMED_ENTITIES:
            return "Unknown", 0.50, "named_entity"
        if self._is_hybrid_taglish(w):
            return "Unknown", 0.50, "hybrid_mixed"
        if w in TAGALOG_CLOSED_CLASS:
            return "Tagalog", 0.99, "tl_closed"
        if w in TAGLISH_HOMOGRAPHS:
            return "HOMOGRAPH", 0.50, "homograph_pending"

        # Possessive/contraction check (e.g., binay's, pnoy's, it's, don't)
        if "'" in w:
            stem = w.split("'", 1)[0]
            if stem in PHILIPPINE_NAMED_ENTITIES:
                return "Unknown", 0.50, "named_entity_poss"

        ze = zipf_frequency(w, "en")
        zf = zipf_frequency(w, "fil")
        ce = float(self.detector.compute_language_confidence(w, Language.ENGLISH))
        ct = float(self.detector.compute_language_confidence(w, Language.TAGALOG))

        if ze > 0.0 or zf > 0.0:
            diff = ze - zf
            if diff >= 0.40:
                conf = min(0.99, 0.65 + 0.10 * diff)
                return "English", conf, "wf_en"
            if diff <= -0.40:
                conf = min(0.99, 0.65 + 0.10 * (-diff))
                return "Tagalog", conf, "wf_tl"
            # Narrow Zipf margin (common for English loanwords present in Taglish web text):
            # resolve when both wordfreq direction and lingua character n-grams agree
            if ze >= 4.0 and ze > zf and ce >= 0.58:
                return "English", ce, "wf_lingua_en"
            if zf >= 4.0 and zf > ze and ct >= 0.65:
                return "Tagalog", ct, "wf_lingua_tl"
            if ce >= 0.72 and ze >= zf:
                return "English", ce, "lingua_en"
            if ct >= 0.72 and zf >= ze:
                return "Tagalog", ct, "lingua_tl"
            return "Unknown", max(ce, ct), "ambiguous_close_freq"

        # OOV in both wordfreq lexicons: rely conservatively on character n-grams
        if ct >= 0.75:
            return "Tagalog", ct, "lingua_tl_oov"
        if ce >= 0.82:
            return "English", ce, "lingua_en_oov"
        return "Unknown", max(ce, ct), "oov_unknown"

    def tag_sentence(self, tokens: List[Dict[str, str]]) -> List[Dict[str, object]]:
        word_indices = [i for i, tk in enumerate(tokens) if tk["kind"] == "WORD"]
        pass1: Dict[int, Tuple[str, float, str]] = {
            idx: self._classify_lexical_pass1(tokens[idx]["lexical"]) for idx in word_indices
        }

        # Pass 2: disambiguate bilingual homographs via +/-2 resolved lexical neighbors
        for pos_in_words, idx in enumerate(word_indices):
            lang, conf, sub = pass1[idx]
            if lang != "HOMOGRAPH":
                continue
            w = tokens[idx]["lexical"].lower()
            left = word_indices[max(0, pos_in_words - 2): pos_in_words]
            right = word_indices[pos_in_words + 1: min(len(word_indices), pos_in_words + 3)]
            neighbor_langs = [pass1[n_i][0] for n_i in left + right if pass1[n_i][0] in {"English", "Tagalog"}]

            # Specific Tagalog syntactic cues for 'to' ("na to", "sa ... to") and 'may' ("na may")
            prev_word = tokens[word_indices[pos_in_words - 1]]["lexical"].lower() if pos_in_words > 0 else ""
            if w == "to" and prev_word in {"na", "ng"}:
                pass1[idx] = ("Tagalog", 0.85, "context_tl_cue")
                continue
            if w == "may" and prev_word in {"na", "ang", "kung", "wala", "may"}:
                pass1[idx] = ("Tagalog", 0.85, "context_tl_cue")
                continue

            n_en = sum(1 for l in neighbor_langs if l == "English")
            n_tl = sum(1 for l in neighbor_langs if l == "Tagalog")
            if n_en > n_tl and (n_en - n_tl) >= 1:
                ctx_conf = min(0.90, 0.65 + 0.08 * (n_en - n_tl))
                if ctx_conf >= self.conf_threshold:
                    pass1[idx] = ("English", ctx_conf, "context_en")
                else:
                    pass1[idx] = ("Unknown", ctx_conf, "homograph_lowconf")
            elif n_tl > n_en and (n_tl - n_en) >= 1:
                ctx_conf = min(0.90, 0.65 + 0.08 * (n_tl - n_en))
                if ctx_conf >= self.conf_threshold:
                    pass1[idx] = ("Tagalog", ctx_conf, "context_tl")
                else:
                    pass1[idx] = ("Unknown", ctx_conf, "homograph_lowconf")
            else:
                pass1[idx] = ("Unknown", 0.50, "homograph_tied")

        annotated: List[Dict[str, object]] = []
        for idx, tk in enumerate(tokens):
            if tk["kind"] == "WORD":
                lang, conf, sub = pass1[idx]
                annotated.append({**tk, "lang": lang, "conf": round(conf, 4), "sublabel": sub})
            else:
                annotated.append({**tk, "lang": "EXCLUDED", "conf": np.nan, "sublabel": tk["kind"]})
        return annotated


# ---------------------------------------------------------------------------
# 4. CMI Computation
# ---------------------------------------------------------------------------
def compute_sentence_cmi(annotated_tokens: List[Dict[str, object]], other_lang: str) -> Dict[str, object]:
    """
    Compute sentence-level CMI = 100 * (H_max - H_other) / N, excluding Unknown
    and non-lexical tokens. Sentences with N < 2 receive NaN for CMI.
    Also computes companion Gambäck & Das (2014) CMI = 100 * H_other / N.
    """
    word_tokens = [t for t in annotated_tokens if t["kind"] == "WORD"]
    excluded_tokens = [t for t in annotated_tokens if t["kind"] != "WORD"]

    n_en = sum(1 for t in word_tokens if t["lang"] == "English")
    n_other = sum(1 for t in word_tokens if t["lang"] == other_lang)
    n_unk = sum(1 for t in word_tokens if t["lang"] == "Unknown")
    n_lexical = len(word_tokens)
    n_assigned = n_en + n_other

    h_max = max(n_en, n_other)
    h_other = min(n_en, n_other)

    if n_assigned >= 2:
        cmi = 100.0 * (h_max - h_other) / n_assigned
        cmi_gd = 100.0 * h_other / n_assigned
        cmi_valid = True
    else:
        cmi = np.nan
        cmi_gd = np.nan
        cmi_valid = False

    unknown_prop = (n_unk / n_lexical) if n_lexical > 0 else np.nan
    has_both_langs = bool(n_en >= 1 and n_other >= 1)
    mean_conf_assigned = (
        float(np.mean([t["conf"] for t in word_tokens if t["lang"] in {"English", other_lang}]))
        if n_assigned > 0
        else np.nan
    )

    return {
        "n_raw_tokens": len(annotated_tokens),
        "n_excluded_tokens": len(excluded_tokens),
        "n_lexical_tokens": n_lexical,
        "n_assigned_tokens": n_assigned,
        "n_english": n_en,
        f"n_{other_lang.lower()}": n_other,
        "n_unknown": n_unk,
        "unknown_prop": unknown_prop,
        "h_max": h_max,
        "h_other": h_other,
        "cmi": cmi,
        "cmi_gamback_das": cmi_gd,
        "cmi_valid": cmi_valid,
        "has_both_languages": has_both_langs,
        "mean_conf_assigned": mean_conf_assigned,
        "tokens_json": json.dumps([t["lexical"] for t in word_tokens], ensure_ascii=False),
        "lang_tags_json": json.dumps([t["lang"] for t in word_tokens], ensure_ascii=False),
        "confidences_json": json.dumps([t["conf"] for t in word_tokens], ensure_ascii=False),
        "sublabels_json": json.dumps([t["sublabel"] for t in word_tokens], ensure_ascii=False),
        "excluded_kinds_json": json.dumps(dict(Counter(t["kind"] for t in excluded_tokens)), ensure_ascii=False),
        "annotated_trace": " ".join(f"{t['lexical']}/{t['lang']}({t['conf']:.2f})" for t in word_tokens),
    }


def process_dataset(df: pd.DataFrame, dataset_name: str, other_lang: str, lid_model) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        toks = tokenize_sentence(row["text"])
        annotated = lid_model.tag_sentence(toks)
        metrics = compute_sentence_cmi(annotated, other_lang=other_lang)
        rows.append({
            "sentence_id": row["sentence_id"],
            "row_idx": int(row["row_idx"]),
            "pred_id": int(row["pred_id"]),
            "dataset": dataset_name,
            "label": int(row["label"]),
            "lang": row["lang"],
            "text": row["text"],
            **metrics,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Statistical Analysis
# ---------------------------------------------------------------------------
def bootstrap_mean_diff_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    alpha: float = 0.05,
) -> Tuple[float, float, float, float]:
    """Independent bootstrap 95% CI for mean(x) - mean(y)."""
    rng = np.random.default_rng(seed)
    obs_diff = float(np.mean(x) - np.mean(y))
    nx, ny = len(x), len(y)
    boot_diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        bx = x[rng.integers(0, nx, size=nx)]
        by = y[rng.integers(0, ny, size=ny)]
        boot_diffs[b] = np.mean(bx) - np.mean(by)
    ci_lo = float(np.percentile(boot_diffs, 100 * (alpha / 2)))
    ci_hi = float(np.percentile(boot_diffs, 100 * (1 - alpha / 2)))
    boot_se = float(np.std(boot_diffs, ddof=1))
    return obs_diff, boot_se, ci_lo, ci_hi


def cohens_d_independent(x: np.ndarray, y: np.ndarray) -> float:
    nx, ny = len(x), len(y)
    vx = np.var(x, ddof=1)
    vy = np.var(y, ddof=1)
    pooled_sd = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    return float((np.mean(x) - np.mean(y)) / pooled_sd) if pooled_sd > 0 else 0.0


def summarize_and_compare(
    df_h: pd.DataFrame, df_t: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Compute descriptive stats per dataset and statistical comparison."""
    summary_rows = []
    for name, df, other_col in [
        ("Hinglish", df_h, "n_hindi"),
        ("Taglish", df_t, "n_tagalog"),
    ]:
        valid = df[df["cmi_valid"]].copy()
        cmi_vals = valid["cmi"].to_numpy(dtype=float)
        cmi_gd = valid["cmi_gamback_das"].to_numpy(dtype=float)
        q1, q3 = np.percentile(cmi_vals, [25, 75])
        total_lex = int(df["n_lexical_tokens"].sum())
        total_unk = int(df["n_unknown"].sum())
        total_en = int(df["n_english"].sum())
        total_other = int(df[other_col].sum())

        summary_rows.append({
            "section": "descriptive",
            "dataset": name,
            "metric": "summary",
            "n_sentences_total": int(len(df)),
            "n_sentences_valid_cmi": int(len(valid)),
            "n_sentences_excluded_lt2": int((~df["cmi_valid"]).sum()),
            "cmi_mean": float(np.mean(cmi_vals)),
            "cmi_sd": float(np.std(cmi_vals, ddof=1)),
            "cmi_median": float(np.median(cmi_vals)),
            "cmi_q1": float(q1),
            "cmi_q3": float(q3),
            "cmi_iqr": float(q3 - q1),
            "cmi_min": float(np.min(cmi_vals)),
            "cmi_max": float(np.max(cmi_vals)),
            "cmi_gd_mean": float(np.mean(cmi_gd)),
            "cmi_gd_median": float(np.median(cmi_gd)),
            "total_lexical_tokens": total_lex,
            "total_english_tokens": total_en,
            "total_other_lang_tokens": total_other,
            "total_unknown_tokens": total_unk,
            "unknown_token_prop_corpus": float(total_unk / total_lex) if total_lex > 0 else np.nan,
            "unknown_token_prop_sent_mean": float(df["unknown_prop"].mean()),
            "prop_both_langs_all": float(df["has_both_languages"].mean()),
            "prop_both_langs_valid": float(valid["has_both_languages"].mean()),
        })

    xh = df_h.loc[df_h["cmi_valid"], "cmi"].to_numpy(dtype=float)
    xt = df_t.loc[df_t["cmi_valid"], "cmi"].to_numpy(dtype=float)

    mw = stats.mannwhitneyu(xh, xt, alternative="two-sided")
    u_stat = float(mw.statistic)
    p_mw = float(mw.pvalue)
    n1, n2 = len(xh), len(xt)
    # Vargha-Delaney A12 = P(X_H > X_T) + 0.5 * P(X_H == X_T) = U / (n1 * n2)
    a12 = u_stat / (n1 * n2)
    # Rank-biserial correlation r_rb = 2 * A12 - 1 (positive => Hinglish > Taglish)
    r_rb = 2.0 * a12 - 1.0

    obs_diff, boot_se, ci_lo, ci_hi = bootstrap_mean_diff_ci(xh, xt, n_boot=n_boot, seed=seed)
    d_eff = cohens_d_independent(xh, xt)

    comp = {
        "section": "comparison_hinglish_minus_taglish",
        "dataset": "Hinglish_vs_Taglish",
        "metric": "cmi",
        "n_sentences_valid_cmi": f"{n1} vs {n2}",
        "mean_diff_h_minus_t": obs_diff,
        "boot_se": boot_se,
        "boot_ci95_lo": ci_lo,
        "boot_ci95_hi": ci_hi,
        "median_diff_h_minus_t": float(np.median(xh) - np.median(xt)),
        "mannwhitney_u": u_stat,
        "mannwhitney_p": p_mw,
        "vargha_delaney_a12": a12,
        "rank_biserial_r": r_rb,
        "cohens_d": d_eff,
    }
    summary_rows.append(comp)
    return pd.DataFrame(summary_rows), comp


# ---------------------------------------------------------------------------
# 6. Merge Predictions & Analyze Relationship with Model Performance
# ---------------------------------------------------------------------------
def load_and_merge_predictions(df_h: pd.DataFrame, df_t: pd.DataFrame) -> pd.DataFrame:
    """Merge sentence-level CMI with zero-shot and LoRA predictions."""
    specs = [
        ("Hinglish", "SEA-LION Zero-Shot", "zeroshot", df_h, RESULTS_DIR / "sealion_zeroshot/sealion_preds_hinglish_test.csv", True),
        ("Hinglish", "Llama-3.1 Zero-Shot", "zeroshot", df_h, RESULTS_DIR / "llama31_zeroshot/llama31_preds_hinglish_test.csv", True),
        ("Hinglish", "SEA-LION Hinglish-LoRA (In-Domain)", "lora", df_h, RESULTS_DIR / "sealion_hing_tf_preds_hinglish_test.csv", False),
        ("Hinglish", "SEA-LION Taglish-LoRA (Transfer)", "lora", df_h, RESULTS_DIR / "sealion_indomain_preds_hinglish_test.csv", False),
        ("Taglish", "SEA-LION Zero-Shot", "zeroshot", df_t, RESULTS_DIR / "sealion_zeroshot/sealion_preds_taglish_test.csv", True),
        ("Taglish", "Llama-3.1 Zero-Shot", "zeroshot", df_t, RESULTS_DIR / "llama31_zeroshot/llama31_preds_taglish_test.csv", True),
        ("Taglish", "SEA-LION Taglish-LoRA (In-Domain)", "lora", df_t, RESULTS_DIR / "sealion_indomain_preds_taglish_test.csv", False),
        ("Taglish", "SEA-LION Hinglish-LoRA (Transfer)", "lora", df_t, RESULTS_DIR / "sealion_hing_tf_preds_taglish_test.csv", False),
    ]
    merged_frames = []
    for ds_name, model_label, regime, cmi_df, pred_path, is_zs in specs:
        if not pred_path.is_file():
            continue
        if is_zs:
            pdf, log = load_zero_shot_prediction_csv(pred_path)
        else:
            pdf = load_clean_prediction_csv(pred_path)
            log = {}
        assert len(pdf) == len(cmi_df), f"Length mismatch in {pred_path}"
        assert (pdf["gold"].to_numpy() == cmi_df["label"].to_numpy()).all(), f"Gold mismatch in {pred_path}"
        if not is_zs:
            assert (pdf["pred_text_raw"].to_numpy() == cmi_df["text"].to_numpy()).all(), f"Text mismatch in {pred_path}"

        m = cmi_df.merge(
            pdf[["row_idx", "pred", "score_negative", "score_neutral", "score_positive"]],
            on="row_idx",
            how="inner",
            validate="one_to_one",
        )
        m["model_name"] = model_label
        m["regime"] = regime
        m["correct"] = (m["label"] == m["pred"]).astype(int)
        # Margin of gold class log-prob/logit score over best competing class
        score_mat = m[["score_negative", "score_neutral", "score_positive"]].to_numpy()
        gold_idx = m["label"].to_numpy()
        gold_scores = score_mat[np.arange(len(m)), gold_idx]
        other_scores = np.where(
            np.eye(3, dtype=bool)[gold_idx], -np.inf, score_mat
        ).max(axis=1)
        m["gold_score_margin"] = gold_scores - other_scores
        merged_frames.append(m)
        print(f"  Merged {ds_name} | {model_label}: n={len(m)}, acc={m['correct'].mean():.4f}, parser_notes={log}")
    return pd.concat(merged_frames, ignore_index=True)


def analyze_cmi_model_relationship(merged_df: pd.DataFrame) -> pd.DataFrame:
    """Compare CMI between correct/incorrect predictions, correlations, and confounder-adjusted logit."""
    results = []
    for (ds_name, model_name, regime), grp in merged_df.groupby(["dataset", "model_name", "regime"], sort=False):
        valid = grp[grp["cmi_valid"]].copy()
        c_corr = valid.loc[valid["correct"] == 1, "cmi"].to_numpy()
        c_inc = valid.loc[valid["correct"] == 0, "cmi"].to_numpy()

        mw = stats.mannwhitneyu(c_corr, c_inc, alternative="two-sided")
        a12 = float(mw.statistic) / (len(c_corr) * len(c_inc))
        r_rb = 2.0 * a12 - 1.0

        r_pb, p_pb = stats.pointbiserialr(valid["correct"], valid["cmi"])
        rho_sp, p_sp = stats.spearmanr(valid["cmi"], valid["correct"])
        rho_margin, p_margin = stats.spearmanr(valid["cmi"], valid["gold_score_margin"])

        # Confounder-adjusted logistic regression:
        # correct ~ cmi_z + C(label) + len_z + unk_z
        valid["cmi_z"] = (valid["cmi"] - valid["cmi"].mean()) / valid["cmi"].std(ddof=1)
        valid["len_z"] = (valid["n_lexical_tokens"] - valid["n_lexical_tokens"].mean()) / valid["n_lexical_tokens"].std(ddof=1)
        valid["unk_z"] = (valid["unknown_prop"] - valid["unknown_prop"].mean()) / max(valid["unknown_prop"].std(ddof=1), 1e-9)

        logit_fit = smf.logit("correct ~ cmi_z + C(label) + len_z + unk_z", data=valid).fit(disp=False)
        cmi_beta_z = float(logit_fit.params["cmi_z"])
        cmi_or_z = float(np.exp(cmi_beta_z))
        cmi_p_adj = float(logit_fit.pvalues["cmi_z"])

        # Also fit unstandardized per-10-CMI-points model for interpretable OR
        valid["cmi_10"] = valid["cmi"] / 10.0
        logit_10 = smf.logit("correct ~ cmi_10 + C(label) + n_lexical_tokens + unknown_prop", data=valid).fit(disp=False)
        or_per_10cmi = float(np.exp(logit_10.params["cmi_10"]))

        # Accuracy by bilingual vs monolingual subset
        acc_mixed = float(valid.loc[valid["has_both_languages"], "correct"].mean())
        n_mixed = int(valid["has_both_languages"].sum())
        acc_mono = float(valid.loc[~valid["has_both_languages"], "correct"].mean())
        n_mono = int((~valid["has_both_languages"]).sum())

        results.append({
            "dataset": ds_name,
            "model_name": model_name,
            "regime": regime,
            "n_valid": int(len(valid)),
            "accuracy_valid": float(valid["correct"].mean()),
            "n_correct": int(len(c_corr)),
            "n_incorrect": int(len(c_inc)),
            "cmi_mean_correct": float(np.mean(c_corr)),
            "cmi_median_correct": float(np.median(c_corr)),
            "cmi_mean_incorrect": float(np.mean(c_inc)),
            "cmi_median_incorrect": float(np.median(c_inc)),
            "mw_u": float(mw.statistic),
            "mw_p": float(mw.pvalue),
            "rank_biserial_r": r_rb,
            "pointbiserial_r": float(r_pb),
            "pointbiserial_p": float(p_pb),
            "spearman_rho_correct": float(rho_sp),
            "spearman_p_correct": float(p_sp),
            "spearman_rho_margin": float(rho_margin),
            "spearman_p_margin": float(p_margin),
            "logit_adj_beta_per_sd": cmi_beta_z,
            "logit_adj_or_per_sd": cmi_or_z,
            "logit_adj_or_per_10cmi": or_per_10cmi,
            "logit_adj_p": cmi_p_adj,
            "acc_bilingual_sentences": acc_mixed,
            "n_bilingual_sentences": n_mixed,
            "acc_monolingual_sentences": acc_mono,
            "n_monolingual_sentences": n_mono,
        })
    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# 7. Visualizations
# ---------------------------------------------------------------------------
def make_figures(df_h: pd.DataFrame, df_t: pd.DataFrame, merged_df: pd.DataFrame, seed: int = SEED) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "figure.dpi": 150,
    })

    xh = df_h.loc[df_h["cmi_valid"], "cmi"].to_numpy()
    xt = df_t.loc[df_t["cmi_valid"], "cmi"].to_numpy()
    bins = np.linspace(0, 100, 21)

    # 1. CMI Distribution Histograms (overlaid + faceted)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, vals, title, color in [
        (axes[0], xh, f"Hinglish Test Set (n = {len(xh)})", "#1f77b4"),
        (axes[1], xt, f"Taglish Test Set (n = {len(xt)})", "#d95f02"),
    ]:
        ax.hist(vals, bins=bins, color=color, alpha=0.80, edgecolor="white", weights=np.ones_like(vals) * 100.0 / len(vals))
        ax.axvline(np.mean(vals), color="black", linestyle="--", linewidth=1.6, label=f"Mean = {np.mean(vals):.1f}")
        ax.axvline(np.median(vals), color="darkred", linestyle=":", linewidth=1.8, label=f"Median = {np.median(vals):.1f}")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Sentence-Level CMI = 100 × (H_max − H_other) / N\n(0 = balanced 50/50 mix, 100 = monolingual)")
        ax.set_xlim(0, 100)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(frameon=True)
    axes[0].set_ylabel("Percentage of Sentences (%)")
    fig.suptitle("Sentence-Level Code-Mixing Index (CMI) Distributions", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "cmi_histograms.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Comparative Boxplot
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    bp = ax.boxplot(
        [xh, xt],
        tick_labels=[f"Hinglish\n(n={len(xh)})", f"Taglish\n(n={len(xt)})"],
        patch_artist=True,
        widths=0.45,
        showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=7),
        medianprops=dict(color="black", linewidth=2),
    )
    colors = ["#1f77b4", "#d95f02"]
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)

    # Light jittered strip overlay (seeded)
    rng = np.random.default_rng(seed)
    for pos, vals, c in [(1, xh, "#0d4a7a"), (2, xt, "#993f00")]:
        jitter = rng.normal(pos, 0.06, size=len(vals))
        ax.scatter(jitter, vals, alpha=0.14, s=12, color=c, edgecolors="none")

    ax.set_ylabel("Sentence-Level CMI (100 = monolingual, 0 = 50/50 mix)")
    ax.set_title("Comparison of Sentence-Level CMI: Hinglish vs. Taglish", fontweight="bold")
    ax.set_ylim(-4, 105)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "cmi_boxplot.png", bbox_inches="tight")
    plt.close(fig)

    # 3. CMI vs Zero-Shot Classification Correctness (Scatter + Binned Accuracy)
    zs = merged_df[(merged_df["regime"] == "zeroshot") & (merged_df["cmi_valid"])].copy()
    panels = [
        ("Hinglish", "SEA-LION Zero-Shot"),
        ("Hinglish", "Llama-3.1 Zero-Shot"),
        ("Taglish", "SEA-LION Zero-Shot"),
        ("Taglish", "Llama-3.1 Zero-Shot"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), sharex=True, sharey=True)
    rng = np.random.default_rng(seed)
    for ax, (ds_name, mod_name) in zip(axes.flat, panels):
        sub = zs[(zs["dataset"] == ds_name) & (zs["model_name"] == mod_name)].copy()
        y_jit = sub["correct"].to_numpy() + rng.uniform(-0.08, 0.08, size=len(sub))
        cols = np.where(sub["correct"] == 1, "#2ca02c", "#d62728")
        ax.scatter(sub["cmi"], y_jit, c=cols, alpha=0.22, s=14, edgecolors="none", label="Sentences (jittered 0/1)")

        # Binned mean accuracy across CMI quintiles/bins for visual trend
        edges = np.array([0, 20, 40, 60, 80, 99.99, 100.01])
        bin_x, bin_y, bin_se = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            b = sub[(sub["cmi"] >= lo) & (sub["cmi"] < hi)]
            if len(b) >= 15:
                p = b["correct"].mean()
                bin_x.append(b["cmi"].mean())
                bin_y.append(p)
                bin_se.append(1.96 * np.sqrt(p * (1 - p) / len(b)))
        ax.errorbar(bin_x, bin_y, yerr=bin_se, fmt="-o", color="navy", linewidth=2, markersize=6, capsize=4, label="Binned accuracy (±95% CI)")

        r_pb, p_pb = stats.pointbiserialr(sub["correct"], sub["cmi"])
        ax.set_title(f"{ds_name} — {mod_name}\n(Acc={sub['correct'].mean():.1%}, r={r_pb:+.3f}, p={p_pb:.3f})", fontweight="bold")
        ax.set_ylim(-0.18, 1.18)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0 (Wrong)", "0.25", "0.50", "0.75", "1 (Correct)"])
        ax.grid(alpha=0.3)

    axes[1, 0].set_xlabel("Sentence-Level CMI (0 = balanced mix, 100 = monolingual)")
    axes[1, 1].set_xlabel("Sentence-Level CMI (0 = balanced mix, 100 = monolingual)")
    axes[0, 0].legend(loc="center left", fontsize=9, frameon=True)
    fig.suptitle("Sentence-Level CMI vs. Zero-Shot Classification Correctness", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "cmi_vs_correctness.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. Validation Sampling
# ---------------------------------------------------------------------------
def export_validation_samples(df_h: pd.DataFrame, df_t: pd.DataFrame, n_sample: int = 100, seed: int = SEED) -> None:
    cols = [
        "sentence_id", "row_idx", "label", "text",
        "n_lexical_tokens", "n_assigned_tokens", "n_english",
        "n_unknown", "unknown_prop", "cmi", "cmi_gamback_das", "annotated_trace",
    ]
    vh = df_h.sample(n=min(n_sample, len(df_h)), random_state=seed).sort_values("row_idx")
    vt = df_t.sample(n=min(n_sample, len(df_t)), random_state=seed).sort_values("row_idx")
    vh[cols[:7] + ["n_hindi"] + cols[7:]].to_csv(OUT_DIR / "validation_hinglish_100.csv", index=False, encoding="utf-8")
    vt[cols[:7] + ["n_tagalog"] + cols[7:]].to_csv(OUT_DIR / "validation_taglish_100.csv", index=False, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="CMI Analysis Pipeline for Hinglish & Taglish")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--hinglish-tau", type=float, default=HINGLISH_CONF_THRESHOLD)
    parser.add_argument("--taglish-tau", type=float, default=TAGLISH_CONF_THRESHOLD)
    args = parser.parse_args()

    seed = args.seed
    n_boot = args.n_boot
    np.random.seed(seed)
    torch.manual_seed(seed)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Inspect datasets
    df_h_raw = inspect_test_dataset(DATA_DIR / "hinglish_test.csv", "hinglish")
    df_t_raw = inspect_test_dataset(DATA_DIR / "taglish_test.csv", "taglish")

    # 2 & 3 & 4. Tokenize, run LID, and compute sentence-level CMI
    print("\n[Running Hinglish LID + CMI...]")
    hing_lid = HinglishLID(conf_threshold=args.hinglish_tau)
    df_h = process_dataset(df_h_raw, "Hinglish", "Hindi", hing_lid)

    print("[Running Taglish LID + CMI...]")
    tag_lid = TaglishLID(conf_threshold=args.taglish_tau)
    df_t = process_dataset(df_t_raw, "Taglish", "Tagalog", tag_lid)

    df_h.to_csv(OUT_DIR / "cmi_hinglish.csv", index=False, encoding="utf-8")
    df_t.to_csv(OUT_DIR / "cmi_taglish.csv", index=False, encoding="utf-8")

    # 5. Statistical comparison
    summary_df, comp = summarize_and_compare(df_h, df_t, n_boot=n_boot, seed=seed)
    summary_df.to_csv(OUT_DIR / "cmi_summary.csv", index=False, encoding="utf-8")
    print("\n[CMI Summary]")
    print(summary_df.to_string(index=False))

    # 6 & 7. Model performance relationship
    print("\n[Merging Predictions & Modeling CMI-Performance Relationship...]")
    merged_df = load_and_merge_predictions(df_h, df_t)
    rel_df = analyze_cmi_model_relationship(merged_df)
    rel_df.to_csv(OUT_DIR / "cmi_model_relationship.csv", index=False, encoding="utf-8")
    print("\n[CMI vs Model Performance]")
    print(rel_df.to_string(index=False))

    # Figures & Validation Samples
    make_figures(df_h, df_t, merged_df, seed=seed)
    export_validation_samples(df_h, df_t, n_sample=100, seed=seed)
    print(f"\nAll outputs written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
