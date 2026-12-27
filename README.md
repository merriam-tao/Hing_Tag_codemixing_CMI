# Hing_Tag_codemixing_CMI
# Code-Mixing Index (CMI) Analysis Report: Hinglish vs. Taglish

## 1. Objective & Data Inspection
This study measures sentence-level code-mixing intensity in the Hinglish and Taglish sentiment classification test sets to evaluate whether code-mixing differences help explain zero-shot and cross-lingual transfer performance differences between SEA-LION v3 8B-IT and Llama 3.1 8B-Instruct.

- **Hinglish test set** ([hinglish_test.csv](file:///E:/UU/UU-LT/26fall/R&D/project/data_splits/hinglish_test.csv), derived from `RTT1/SentiMix`): `n = 900` unique texts, columns `['text', 'label', 'lang']`, zero nulls, balanced sentiment classes (`300` Negative / `300` Neutral / `300` Positive). Contains pre-tokenized Twitter artifacts: spaced `@` mentions (`3,226` raw tokens), spaced `https // t . co / ...` URLs (`3,371` raw tokens), `RT` markers (`153`), emojis (`206`), and truncation ellipses (`…`).
- **Taglish test set** ([taglish_test.csv](file:///E:/UU/UU-LT/26fall/R&D/project/data_splits/taglish_test.csv), derived from `jjjardev/tagasenti`): `n = 900` unique texts, columns `['text', 'label', 'lang']`, zero nulls, balanced sentiment classes (`300` Negative / `300` Neutral / `300` Positive). Blends e-commerce reviews with political/news posts (`0` Twitter mentions/emojis).

All original datasets and prediction files remain unmodified.

---

## 2. Methodology

### Tokenization & Language-Independent Filtering
Starting from whitespace splitting, the pipeline separates outer punctuation and emojis while preserving internal apostrophes and hyphens (normalizing curly apostrophes without stemming or case-folding stored tokens). Language-independent tokens (`RT_MARKER`, `URL`, `MENTION`, `PUNCT`, `EMOJI`, `EMOTICON`, `NUMBER`, `ALPHANUM`, `SYMBOL`) are retained in token metadata (`excluded_kinds_json`) and excluded from CMI denominators.

### Token-Level Language Identification (LID)
- **Hinglish**: Context-aware mBERT token classifier trained on LinCE Hinglish tweets (`sagorsarker/codeswitch-hineng-lid-lince`) with `@user` mention masking, URL omission from transformer context, direct Devanagari script detection (`Hindi`), and softmax confidence gating ($\tau = 0.60$). LinCE non-language/entity tags (`ne`, `other`, `fw`, `ambiguous`, `mixed`, `unk`, `O`) and predictions below $0.60$ map to `Unknown`.
- **Taglish**: Hybrid five-stage CPU pipeline combining:
  1. Language-neutral discourse particle (`ok`, `okay`, `haha`, `huhu`) and Philippine named-entity (`Binay`, `Duterte`, `Roxas`, `Shopee`, `Manila`) filtering $\rightarrow$ `Unknown`.
  2. Intra-word Tagalog-English hybrid detector (e.g., `nag-react`, `i-update`, `inopen`, `iship`, `panggift`) $\rightarrow$ `Unknown` (`hybrid_mixed`).
  3. Unambiguous Tagalog closed-class & SMS shorthand lexicon (`sya`, `nya`, `lng`, `ung`, `kc`, `pwdeng`) $\rightarrow$ `Tagalog`.
  4. `wordfreq` (`'en'` vs `'fil'`) Zipf frequency differential paired with `lingua-language-detector` (`ENGLISH` vs `TAGALOG`) character n-gram confidence ($\tau = 0.62$).
  5. Local `[-2, +2]` context disambiguation and syntactic cues for bilingual homographs (`to`, `at`, `may`, `man`, `no`, `in`, `an`, `o`, `e`).

### Sentence-Level CMI
Computed per the task specification as:
$$\text{CMI} = 100 \times \frac{H_{\max} - H_{\text{other}}}{N}$$
where $H_{\max} \ge H_{\text{other}}$ are the token counts of the majority and minority assigned languages and $N = H_{\max} + H_{\text{other}}$ (excluding `Unknown`). Sentences with $N < 2$ are assigned `NaN` (`9` Hinglish tweets—6 consisting solely of `@mentions`/URLs, 1 of `"Ha ha ha haaaaa"`, and 2 with only 1 assigned token—and `0` Taglish sentences). Under this metric, `100` denotes a monolingual sentence ($H_{\text{other}} = 0$) and `0` denotes a balanced 50/50 mix. For comparability with Gambäck & Das (2014), `cmi_gamback_das = 100 * H_other / N = (100 - CMI) / 2` is also recorded.

---

## 3. Descriptive & Inferential CMI Results

| Metric | Hinglish (`n = 891` valid / `900` total) | Taglish (`n = 900` valid / `900` total) |
| :--- | :---: | :---: |
| Excluded sentences ($N < 2$) | 9 (1.0%) | 0 (0.0%) |
| **Mean CMI** (SD) | **71.70** (29.58) | **70.80** (29.92) |
| **Median CMI** (IQR; Q1–Q3) | **80.00** (45.80; 54.20–100.00) | **77.78** (50.00; 50.00–100.00) |
| Min – Max CMI | 0.00 – 100.00 | 0.00 – 100.00 |
| Companion Gambäck & Das CMI (Mean / Median) | 14.15 / 10.00 | 14.60 / 11.11 |
| Lexical tokens (English / Other / Unknown) | 14,976 (5,084 / 8,379 / 1,513) | 16,659 (4,056 / 11,468 / 1,135) |
| **Unknown token proportion** (corpus / sent. mean) | **10.10%** / 10.86% | **6.81%** / 7.13% |
| **Bilingual sentences** ($H_{\text{other}} \ge 1$, valid / all) | **66.33%** / 65.67% | **65.11%** / 65.11% |

### Statistical Comparison (Hinglish vs. Taglish)
- **Difference in Mean CMI** (Hinglish $-$ Taglish): **+0.90** points (bootstrap SE = 1.40, 95% bootstrap CI = **[-1.93, +3.60]**, $B = 10{,}000$, `seed=42`).
- **Difference in Median CMI**: +2.22 points.
- **Mann–Whitney U test** (two-sided): $U = 406{,}511.0$, **$p = 0.6040$**.
- **Effect sizes**: Vargha–Delaney $A_{12} = 0.5069$, rank-biserial correlation $r_{\text{rb}} = +0.0139$, Cohen's $d = +0.0302$.

**Interpretation (Statistical vs. Practical Significance):** Neither statistically significant ($p = 0.604$, 95% CI spans zero) nor practically meaningful ($d = 0.03$, $<1$ point difference on a 0–100 scale). Both test sets exhibit nearly identical overall code-mixing intensity and bilingual sentence prevalence (~65–66%), as shown in [cmi_histograms.png](file:///E:/UU/UU-LT/26fall/R&D/project/cmi_analysis/figures/cmi_histograms.png) and [cmi_boxplot.png](file:///E:/UU/UU-LT/26fall/R&D/project/cmi_analysis/figures/cmi_boxplot.png).

However, **matrix-language dominance differs sharply**: among valid sentences, **34.0%** (`303/891`) of Hinglish sentences are English-dominant (`159` monolingual English, `144` mixed English-dominant) vs. **64.3%** (`573/891`) Hindi-dominant; in Taglish, **83.9%** (`755/900`) are Tagalog-dominant (`272` monolingual Tagalog, `483` mixed Tagalog-dominant) vs. only **14.2%** (`128/900`) English-dominant.

---

## 4. Relationship with Model Performance & Confounders

Merging sentence-level CMI with the 900-item model prediction files (verified 900/900 on gold labels) yields ([cmi_model_relationship.csv](file:///E:/UU/UU-LT/26fall/R&D/project/cmi_analysis/cmi_model_relationship.csv), [cmi_vs_correctness.png](file:///E:/UU/UU-LT/26fall/R&D/project/cmi_analysis/figures/cmi_vs_correctness.png)):

| Dataset | Model | Acc (Valid) | Mean CMI (Correct vs. Wrong) | Unadjusted $r_{\text{pb}}$ ($p$) | Adjusted Logit OR / SD ($p$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Hinglish | SEA-LION Zero-Shot | 57.2% | 71.85 vs. 71.49 | +0.006 (0.858) | 0.934 (0.392) |
| Hinglish | Llama-3.1 Zero-Shot | 51.1% | 73.63 vs. 69.68 | +0.067 (0.047) | 1.078 (0.369) |
| Taglish | SEA-LION Zero-Shot | 61.0% | 70.86 vs. 70.71 | +0.003 (0.940) | 0.865 (0.074) |
| Taglish | Llama-3.1 Zero-Shot | 54.2% | 72.56 vs. 68.71 | +0.064 (0.055) | 0.924 (0.371) |
| Hinglish | SEA-LION Hinglish-LoRA | 69.9% | 71.50 vs. 72.16 | -0.010 (0.758) | 0.988 (0.871) |
| Hinglish | SEA-LION Taglish-LoRA (Transfer) | 64.9% | 72.43 vs. 70.34 | +0.034 (0.314) | 1.120 (0.194) |
| Taglish | SEA-LION Taglish-LoRA | 80.9% | 71.92 vs. 66.07 | +0.077 (0.021) | 1.153 (0.114) |
| Taglish | SEA-LION Hinglish-LoRA (Transfer) | 54.9% | 68.97 vs. 73.03 | -0.067 (0.043) | **0.758 (0.0016)** |

*Adjusted logistic regression controls for `C(label)` (sentiment class), `n_lexical_tokens` (sentence length), and `unknown_prop`.*

### Key Exploratory Findings
1. **Confounding by Sentiment Class**: Unadjusted correlations for Llama-3.1 Zero-Shot ($r = +0.067, p = 0.047$ on Hinglish; $r = +0.064, p = 0.055$ on Taglish) **vanish after confounder adjustment** ($p = 0.369$ and $p = 0.371$). Positive sentences (`label=2`) in Taglish are substantially more code-mixed (mean CMI = `62.80`, `71.3%` bilingual) than Negative (`74.98`) or Neutral (`74.55`) sentences—reflecting positive Shopee Taglish reviews vs. negative political Tagalog tweets—and zero-shot models suffer from severe negative-prediction bias on Positive items (`F1_pos = 0.304` for Llama 3.1). Thus, sentiment class confounds raw CMI–accuracy correlations.
2. **CMI Does Not Explain Zero-Shot Performance Gaps**: Because Hinglish and Taglish have virtually identical CMI distributions, and CMI shows no robust confounder-adjusted effect on zero-shot correctness, SEA-LION's advantage on Taglish over Hinglish (`61.0%` vs `57.1%` Acc; `+5.2` Macro-F1) is better explained by Southeast Asian pretraining coverage (Tagalog exposure) rather than lower code-mixing intensity.
3. **Asymmetry in Cross-Lingual LoRA Transfer Explained by Matrix Language**: For `SEA-LION Hinglish-LoRA (Transfer)` on Taglish, higher CMI predicts **lower** transfer accuracy ($\text{OR} = 0.758$ per SD, $p = 0.0016$). Stratifying by dominant language reveals why: Hinglish-LoRA retains strong accuracy on `Monolingual_English` (`69.0%`) and `Balanced_50_50` (`70.6%`) Taglish items, but drops to **`48.9%`** on `Monolingual_Tagalog` items (`n = 272`, which make up 86.6% of Taglish `CMI = 100` sentences)—below zero-shot SEA-LION (`57.4%`). Conversely, `Taglish-LoRA` transfers well to Hinglish (`64.9%`) across both English-mixed (`71.5%`) and Hindi-dominant (`63.4%–66.7%`) items.

---

## 5. Manual Validation Audit (100 Random Sentences per Dataset)

Audited via [validation_hinglish_100.csv](file:///E:/UU/UU-LT/26fall/R&D/project/cmi_analysis/validation_hinglish_100.csv) (`1,675` lexical tokens) and [validation_taglish_100.csv](file:///E:/UU/UU-LT/26fall/R&D/project/cmi_analysis/validation_taglish_100.csv) (`1,828` lexical tokens), sampled with `seed=42`.

- **Tokenization Quality**: High across both sets. Spaced SentiMix mentions (`@ abbas _ nighat`), spaced URLs (`https // t . co / ...`), `RT` prefixes, emojis (`😂😂`), and Taglish hyphenated forms (`pag-asa`, `balat-sibuyas`, `nag-install`) are segmented cleanly. A minor artifact occurs where pre-cleaned apostrophe splits (`didn t`, `it s`) leave single-letter `s` in `Unknown` and `t` in `English`.
- **Hinglish LID Assessment (`8.9%` Unknown in sample; `10.1%` corpus)**:
  - **Strengths**: Accurately separates romanized Hindi morphology and common Twitter shorthand (`nhi`, `h`, `ky`, `krta`, `k`, `m`, `bht`, `aur`, `toh`), distinguishes context-sensitive homographs (`to` as Hindi particle vs. English preposition; `is` as Hindi *इस* vs. English copula), and isolates proper names (`Modi`, `Delhi`, `Congress`, `Allah`, `Hindu-Muslim`) as `ne` $\rightarrow$ `Unknown`.
  - **Observed errors**: Occasional out-of-domain chat shorthand mislabeled as English (`lg` in `L lg gye` $\rightarrow$ `English`, `Wo` before `bf nh` $\rightarrow$ `English`), rare Hindi nouns/honorifics tagged as `ne` (`drishti`, `Taiyaar`, `teray`, `khandan`), and low-confidence borderline drops (`eid` 0.59, `joke` 0.54 $\rightarrow$ `Unknown`).
- **Taglish LID Assessment (`4.6%` Unknown in sample; `6.8%` corpus)**:
  - **Strengths**: High precision on Tagalog closed-class words and chat contractions (`sya`, `nya`, `lng`, `ung`, `hnd`, `wlang`, `kc`, `pinagpalitan`, `nakakatamad`), English review vocabulary (`damaged`, `defective`, `packaging`, `seller`, `order`), context homographs (`na to` $\rightarrow$ `Tagalog`, `true to size` $\rightarrow$ `English`, `may cracked` $\rightarrow$ `Tagalog`), and clean isolation of Taglish morphological hybrids (`i-update`, `nag-install`, `inopen`, `panggift`, `nakaindicate`) into `Unknown`.
  - **Observed errors**: Unlisted proper nouns can leak into `Tagalog` or `English` (`Nograles`, `Padilla`, `Valera` $\rightarrow$ `Tagalog`; `Bahia Bakari` $\rightarrow$ `English`), occasional loanwords/abbreviations near threshold (`fan`, `ky`, `mgbenta`) fall into `Unknown`, and TagaSenti includes occasional Cebuano/Bisaya clauses (`maoy`, `nituki`, `ug`) that are grouped under `Tagalog`.

**Reliability Assessment:** Automatic LID is reliable enough to establish the macro-level equivalence in CMI between Hinglish and Taglish and the large matrix-language asymmetry, though residual token-level noise (~5–10% boundary/shorthand/NE ambiguity) means small sentence-level CMI differences (<5 points) should be treated as approximate rather than exact gold linguistic annotations.
