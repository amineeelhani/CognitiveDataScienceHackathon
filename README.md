# Emotional Profiling of Personality-Conditioned LLM Texts

### A Comparative Analysis Using EmoAtlas and VADER

This repository contains the code and data for a study investigating a simple question: **when a Large Language Model is conditioned on a personality, does that personality leave a measurable trace in the *emotions* of the text it produces?**

To test this, two opposing personas were built with the Big Five (OCEAN) framework — one optimistic, one pessimistic — and used to condition a Mistral model that wrote short opinions on the *same* topic. The resulting texts were then analysed with two deliberately contrasting tools: **VADER** (a single-score sentiment baseline) and **EmoAtlas** (a multi-emotion analyzer based on Plutchik's eight emotions, with a built-in statistical null model and forma mentis networks).

---

## Repository structure

| File | Description |
|------|-------------|
| `Data_generation.ipynb` | Generates the corpus. Defines the two OCEAN personas, prompts the Mistral API with a role-playing framework, and writes the generated opinions to `data.json`. |
| `Analysis.ipynb` | Full analysis pipeline: VADER baseline, EmoAtlas per-text z-scores, emotional flowers, z-score heatmap, statistical tests, and textual forma mentis networks (TFMNs). |
| `data.json` | The generated corpus (~1,194 texts), balanced across the two personas. Used as the input to `Analysis.ipynb`. |
| `README.md` | This file. |

---

## The pipeline

```
OCEAN personas  →  Mistral generation  →  data.json  →  VADER baseline
                                                      →  EmoAtlas (z-scores · flowers · heatmap · TFMNs)
                                                      →  Mann–Whitney U + Cohen's d
```

1. **Data generation** (`Data_generation.ipynb`). Two personas are defined as mirror images on the Big Five: an *optimistic* profile (high Extraversion, high Agreeableness, high Openness, low Neuroticism) and a *pessimistic* one (the reverse). All other attributes (age, gender, education) are held constant, so personality is the only variable that changes. Both personas are asked, via the Mistral API, to write short opinions (80–120 words) on the **same prompt** — how to prepare for a three-hour hackathon exam in cognitive science — at temperature 0.9 to keep outputs varied. The texts are saved to `data.json`.

2. **Analysis** (`Analysis.ipynb`). The corpus is scored two ways and compared:
   - **VADER baseline** — each text's compound sentiment score (−1 to +1) via the NLTK implementation.
   - **EmoAtlas** — per-text z-scores for the eight Plutchik emotions, computed against EmoAtlas's null model; aggregate "emotional flowers" per persona; a mean z-score heatmap; and textual forma mentis networks (TFMNs) showing how words connect.
   - **Statistics** — the two personas are compared with the **Mann–Whitney U** test (non-parametric) and **Cohen's d** (effect size), applied identically to the VADER score and to each of the eight emotion z-scores.

---

## Requirements

The notebooks were developed for Google Colab

**Core dependencies:**

```bash
# EmoAtlas + the English spaCy model
pip install git+https://github.com/MassimoStel/emoatlas
python -m spacy download en_core_web_lg

# Sentiment baseline and stats
pip install nltk scipy pandas numpy matplotlib

# Data generation only
pip install mistralai
```

**NLTK data downloads (run once):**

```python
import nltk
nltk.download('wordnet')        # required by EmoAtlas (English)
nltk.download('vader_lexicon')  # required by VADER
```

---

## Usage

### 1. Generate the data (optional)

`data.json` is already included, so you can skip straight to the analysis. To regenerate it, open `Data_generation.ipynb`, set your **Mistral API key**, and run all cells. The notebook writes a fresh `data.json`.

> Note: text generation uses a paid Mistral API key (model `mistral-small-latest`). Outputs will differ slightly on each run because of the high sampling temperature.

### 2. Run the analysis

Open `Analysis.ipynb` and run the cells in order. The notebook expects `data.json` in the working directory (on Colab it will prompt you to upload it if it isn't found). It will:

- compute and print the VADER baseline (mean compound per persona + Mann–Whitney U + Cohen's d);
- compute per-text EmoAtlas z-scores and the per-persona means;
- draw and save the emotional flowers and the z-score heatmap;
- run the per-emotion statistical tests and produce a results table;
- build and draw the forma mentis networks for a representative text per persona.

---

## Data format

`data.json` is a list of records readable with `pandas.read_json`. Each record has at least:

| Field | Description |
|-------|-------------|
| `text` | The generated opinion (string, ~80–120 words). |
| `persona_label` | `"optimistic"` or `"pessimistic"`. |

The corpus is roughly balanced (≈596 optimistic / ≈598 pessimistic, ~1,194 total).

---

## Outputs

Running `Analysis.ipynb` produces:

- `emoatlas_persona_tests.csv` — per-emotion mean z-scores, Mann–Whitney U, p-values, Cohen's d, and significance.
- `emoatlas_per_text_zscores.csv` — the eight z-scores for every individual text.
- `flower_optimistic.png`, `flower_pessimistic.png` — the emotional flowers.
- `zscore_heatmap.png` — the mean emotion z-score heatmap by persona.
- `fmn_optimistic.png`, `fmn_pessimistic.png` — the forma mentis networks.

---

## Key results

- **VADER** detects a small but significant difference between the personas (Cohen's *d* ≈ 0.26): both groups skew positive, but it cannot say *which* emotions drive the gap.
- **EmoAtlas** reveals specific, interpretable contrasts. The single largest difference is in **trust** (*d* ≈ 0.72, medium-to-large), which the optimistic persona uses far more — a difference VADER's single score cannot isolate. **Fear** is the next clearest contrast, stronger in the pessimistic texts. **Anticipation** is the dominant emotion in *both* personas, consistent with the forward-looking topic.
- The **forma mentis networks** show the two personas organise their language differently: the optimistic one around *taking action*, the pessimistic one around *managing pressure*.

**Takeaway:** personality conditioning leaves a measurable emotional fingerprint, but a multi-dimensional, statistically grounded tool like EmoAtlas is needed to read it.

---

## Methodological notes

- **Per-text vs aggregate z-scores.** The heatmap and statistical tests use z-scores computed **per text and then averaged**; the emotional flowers use a single z-score computed on each persona's **whole corpus at once**. Because the z-score grows with the number of emotional words, the flowers show much larger magnitudes than the heatmap. The two agree on *direction* and *ranking*, not on absolute scale — this is expected.
---

## References

1. C. Hutto and E. Gilbert, "VADER: A parsimonious rule-based model for sentiment analysis of social media text," *Proceedings of the International AAAI Conference on Web and Social Media*, vol. 8, pp. 216–225, 2014.
2. R. Plutchik, "The nature of emotions," *American Scientist*, vol. 89, no. 4, pp. 344–350, 2001.
3. A. Semeraro, S. Vilella, R. Improta, E. S. De Duro, S. M. Mohammad, G. Ruffo, and M. Stella, "EmoAtlas: An emotional network analyzer of texts that merges psychological lexicons, artificial intelligence, and network science," *Behavior Research Methods*, vol. 57, article 77, 2025.
4. S. M. Mohammad and P. D. Turney, "Crowdsourcing a word-emotion association lexicon," *Computational Intelligence*, vol. 29, no. 3, pp. 436–465, 2013.
5. P. T. Costa Jr. and R. R. McCrae, *Revised NEO Personality Inventory (NEO-PI-R) and NEO Five-Factor Inventory (NEO-FFI) Professional Manual.* Odessa, FL: Psychological Assessment Resources, 1992.

---
