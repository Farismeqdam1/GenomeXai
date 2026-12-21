# GenomeXai

AI-driven genomic variant analysis tool for rare disease diagnosis.

GenomeXai takes a free-text case description and a patient VCF file. It runs them through three stages:

1. **Phenotype extraction:** an LLM (LLaMA 3.3 70B via Groq) extracts HPO terms from the case description and suggests a PED (pedigree) file.
2. **Variant prioritization:** Exomiser ranks the variants using the VCF, HPO terms, PED file and inheritance mode.
3. **AI re-ranking:** the top variants are annotated with GeneBe (ACMG), InterVar, ClinGen gene–disease links and PubMed/LitVar literature, then re-ranked by the LLM with a written explanation.

The interface is a Streamlit web app with English and Arabic support.

> **Research use only.** GenomeXai may contain errors and must not be used for medical or diagnostic decisions.

## Requirements

- Python 3.10+
- Java 17+ (for Exomiser)
- `bcftools` and `tabix` (used only for structural variant mode)
- Exomiser CLI 14.1.0 with its hg38 data
- A Groq API key and an NCBI E-utilities API key
- Internet access (ClinGen data, HPO ontology, GeneBe, InterVar, PubMed)

## Setup

1. Install the Python packages:

   ```bash
   pip install -r requirements.txt
   ```

2. Add your API keys:

   ```bash
   cp .streamlit/secrets.toml.example .streamlit/secrets.toml
   ```

   Then edit `.streamlit/secrets.toml` and put in your own keys. Never share this file.

3. Update the paths in `App.py` for your machine. They currently point to `/home/faris/`:

   | Lines | What it is |
   |---|---|
   | 132–133 | Logo images `weblogo.png` and `Logo.png` |
   | 756, 759, 769, 789 | Exomiser `.jar`, `application.properties`, working folder and HTML results |
   | 1859, 1943 | Exomiser YAML file |

   Exomiser runs with `-Xmx48G` (line 754). Lower it if your machine has less memory.

## Run

```bash
streamlit run App.py
```

Then open **http://localhost:8501** in your browser.

On a remote server, open a tunnel from your own computer first, then open the same address:

```bash
ssh -L 8501:localhost:8501 USER@SERVER
```

## Workflow in the app

1. **Case description and VCF upload:** paste the clinical notes (optional) and upload one or more `.vcf` / `.vcf.gz` files.
2. **PED file:** review the extracted HPO terms, then create a PED file from the AI suggestions, upload your own, or skip it.
3. **Exomiser:** pick a preset (Exome, Genome, Structural Variant or Custom), review the YAML and run Exomiser.
4. **Results:** view the AI-ranked variants with ACMG results, ClinGen gene–disease links and related papers, and ask follow-up questions in the AI assistant chat.

## Notes

- The **Model** dropdown in the sidebar has no effect: line 177 resets it, so the app always uses `llama-3.3-70b-versatile` (or `GROQ_MODEL` from `secrets.toml`).
- Optional settings in `secrets.toml`: `GROQ_MODEL` (default `llama-3.3-70b-versatile`) and `MAX_WORKERS` (default `4`).
