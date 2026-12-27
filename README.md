# Hing_Tag_codemixing_CMI

# Code-Mixing Index (CMI) Analysis: Hinglish vs. Taglish

Reproducible CPU-compatible pipeline to quantify sentence-level code-mixing intensity on the Hinglish and Taglish sentiment test sets and evaluate its relationship with zero-shot and fine-tuned LLM performance.

## Directory Contents

| File / Folder | Description |
| :--- | :--- |
| `cmi_analysis.py` | Main end-to-end reproducible Python pipeline. |
| `data/cmi_hinglish.csv` | Sentence-level tokens, LID tags, confidences, CMI, and metadata for Hinglish (`n = 900`). |
| `data/cmi_taglish.csv` | Sentence-level tokens, LID tags, confidences, CMI, and metadata for Taglish (`n = 900`). |
| `output/cmi_summary.csv` | Descriptive statistics and statistical comparison (Mann–Whitney U, effect sizes, bootstrap 95% CI). |
| `output/cmi_model_relationship.csv` | CMI vs. classification correctness (zero-shot & LoRA models), correlations, and confounder-adjusted logistic regressions. |
| `data/validation_hinglish_100.csv` | Seeded (`seed=42`) 100-sentence random audit sample for Hinglish. |
| `data/validation_taglish_100.csv` | Seeded (`seed=42`) 100-sentence random audit sample for Taglish. |
| `figures/` | Generated PNG figures (`cmi_histograms.png`, `cmi_boxplot.png`, `cmi_vs_correctness.png`). |
| `output/analysis_report.md` | Concise summary of methodology, descriptive/inferential findings, validation audit, and limitations. |

## Environment & Dependencies

- **Python**: 3.14 (CPU-only; no GPU required)
- **Core scientific stack**: `pandas`, `numpy`, `scipy`, `statsmodels`, `matplotlib`
- **NLP / LID dependencies**:
  - `torch`, `transformers`, `huggingface_hub` (for `sagorsarker/codeswitch-hineng-lid-lince`)
  - `wordfreq` (multilingual Zipf word frequencies for `'en'` and `'fil'`)
  - `lingua-language-detector` (character n-gram confidence scoring for `Language.ENGLISH` and `Language.TAGALOG`)
  - `emoji` (Unicode emoji detection/stripping)

Install additional LID dependencies if needed:
```bash
pip install wordfreq lingua-language-detector emoji
```

## How to Run

From the project root:
```bash
python cmi_analysis/cmi_analysis.py
```

Optional CLI flags:
```bash
python cmi_analysis/cmi_analysis.py --seed 42 --n-boot 10000 --hinglish-tau 0.60 --taglish-tau 0.62
```

## Methodology Summary

### 1. Tokenization
- Starts from whitespace splitting while preserving `text` verbatim.
- Identifies and excludes language-independent structural spans from CMI counts (retaining them in `n_excluded_tokens` and `excluded_kinds_json`):
  - Twitter `RT` markers, `@mentions` (including SentiMix spaced mentions such as `@ abbas _ nighat`), and spaced/standard URLs (including SentiMix spaced `https // t . co / <hash>`).
  - Standalone punctuation, ASCII emoticons, Unicode emojis, pure numbers/dates, and digit-containing alphanumeric codes (e.g., `3days`, `14-anyos`, `P100`).
- Separates outer punctuation from words while preserving internal apostrophes and hyphens (normalizing curly apostrophes `’` to `'` without case-folding or stemming stored tokens).

### 2. Token-Level Language Identification (LID)
- **Labels**: `English`, `Hindi` (Hinglish) / `Tagalog` (Taglish), and `Unknown`.
- **Hinglish LID**: Uses the LinCE-trained mBERT token classifier `sagorsarker/codeswitch-hineng-lid-lince` (pretrained on romanized Hindi–English tweets with explicit `en`, `hin`, `ne`, `ambiguous`, `mixed`, `fw`, `other`, `unk`, `O` classes). Mentions are passed as `@user` and URLs are omitted from transformer context so noisy handles/hashes do not perturb adjacent predictions. Devanagari tokens are assigned `Hindi` directly; predictions of `en`/`hin` with softmax probability `< 0.60` or non-language tags (`ne`, `other`, `fw`, etc.) are mapped to `Unknown`.
- **Taglish LID**: Uses a five-stage hybrid lexical–morphological–contextual pipeline:
  1. **Language-neutral / proper-noun filter**: Shared discourse particles (`ok`, `okay`, `haha`, `huhu`, etc.) and frequent Philippine named entities (`Binay`, `Duterte`, `Roxas`, `Shopee`, `Manila`, etc.) map to `Unknown`.
  2. **Intra-word hybrid detector**: Tagalog-affixed English stems (e.g., `nag-react`, `i-update`, `inopen`, `iship`, `nakaindicate`) map to `Unknown` (`hybrid_mixed`) rather than forcing a single language.
  3. **Closed-class Tagalog & SMS shorthand lexicon**: Unambiguous Tagalog function words, pronouns, particles, and common chat contractions (`sya`, `nya`, `lng`, `ung`, `kc`, `pwdeng`) map to `Tagalog`.
  4. **Frequency + n-gram scoring**: Combines `wordfreq` Zipf differential (`zipf_frequency(w, 'en')` vs `zipf_frequency(w, 'fil')`) and `lingua` character n-gram confidence (`ENGLISH` vs `TAGALOG`); close-frequency or OOV tokens below threshold map to `Unknown`.
  5. **Local-context disambiguation**: Bilingual homographs (`to`, `at`, `may`, `man`, `no`, `in`, `an`, `o`, `e`) are resolved using a `[-2, +2]` lexical neighbor window and Tagalog syntactic cues (`na to`, `na may`), falling back to `Unknown` on ties.

### 3. Sentence-Level CMI
Calculated per the task specification as:
$$\text{CMI} = 100 \times \frac{H_{\max} - H_{\text{other}}}{N}$$
where $H_{\max}$ is the count of tokens in the majority assigned language, $H_{\text{other}}$ is the count in the minority assigned language, and $N = H_{\max} + H_{\text{other}}$ (excluding `Unknown` and non-lexical tokens). Sentences with $N < 2$ are assigned `NaN` (`cmi_valid = False`). Note that under this definition, `100` corresponds to monolingual ($H_{\text{other}} = 0$) and `0` corresponds to balanced 50/50 code-mixing ($H_{\max} = H_{\text{other}}$); a companion column `cmi_gamback_das = 100 * H_other / N = (100 - CMI) / 2` is also retained for comparability with Gambäck & Das (2014).

### 4. Prediction Merging & Statistical Controls
- Zero-shot prediction CSVs (`sealion_zeroshot`, `llama31_zeroshot`) are parsed using the robust tail-extraction parser adapted from `stats testing/zeroshot_significance_analysis.py` (recovering all 900 records despite trailing commas, 117 GBK/UTF-8 mojibake comma-merges in Hinglish, and 2 unclosed-quote rows in Taglish), verified 900/900 against gold labels in `data_splits/`.
- Associations between CMI and classification correctness are assessed via Mann–Whitney U tests, point-biserial/Spearman correlations, and confounder-adjusted logistic regression (`correct ~ cmi_z + C(label) + len_z + unk_z`).

## Limitations
1. **Different source corpora & registers**: Hinglish (`RTT1/SentiMix`) consists of Twitter posts (often truncated with `…`, heavy `@mentions`/URLs, and informal SMS spellings), whereas Taglish (`jjjardev/tagasenti`) blends Shopee product reviews with political/news tweets.
2. **Taglish named-entity & regional language coverage**: Without a dedicated Taglish NER tagger, unseen proper names (e.g., `Nograles`, `Padilla`) can be assigned to `Tagalog` or `English`; TagaSenti also contains occasional Cebuano/Bisaya clauses whose morphology overlaps with Tagalog.
3. **Hinglish OOD shorthand & NE sensitivity**: LinCE-trained mBERT occasionally maps abbreviated chat tokens (e.g., `lg`) to `English` or rare Hindi nouns (`drishti`, `Taiyaar`) to `ne` (`Unknown`).
4. **CMI directionality & monolingual symmetry**: Both purely English (`CMI = 100`) and purely Hindi/Tagalog (`CMI = 100`) sentences share the maximum CMI score, meaning CMI alone does not distinguish matrix-language dominance; cross-lingual transfer asymmetries depend heavily on which language dominates.
5. **Observational associations**: Correlation and regression results between CMI and model correctness are exploratory and non-causal.

