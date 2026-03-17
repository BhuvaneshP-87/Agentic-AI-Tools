# Case RAG Pipeline

This repo now contains an agentic RAG pipeline that extracts one CSV row per court-opinion PDF using:

- the PDF itself as the primary retrieval source
- `cases.csv` as a small example memory for formatting and label consistency
- the OpenAI Responses API with `file_search` and strict JSON output

## What it does

For each PDF inside `Files 1-200.ZIP`, the pipeline:

1. retrieves a few similar rows from `cases.csv`
2. uploads the target PDF into a temporary vector store
3. asks the model to read the PDF with `file_search`
4. returns one JSON object matching the `cases.csv` schema
5. writes all extracted rows to a new CSV

The output columns match the reference schema exactly:

- `Law_Category`
- `Law_Citation`
- `Disposition_Text`
- `Disposition_Category`
- `Outcome_Code_3`
- `Count Outcome`
- `Year`
- `Jurisdiction`
- `Case Name`
- `Case ID`
- `Judge`
- `Plaintiff`
- `Defendant`
- `Decision Summary`
- `Damages Awarded`
- `Citation`
- `State`

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
export OPENAI_API_KEY=...
```

Optional:

```bash
export OPENAI_MODEL=gpt-5-mini
```

## Run

Dry run first to inspect retrieval and prompts:

```bash
PYTHONPATH=src python3 -m case_rag.cli --dry-run --limit 2
```

Then run extraction:

```bash
PYTHONPATH=src python3 -m case_rag.cli --output-csv outputs/extracted_cases.csv
```

Useful flags:

- `--case-filter "Amazon"` to process only matching filenames
- `--limit 10` to process a smaller batch
- `--model gpt-5.1` if you want a stronger extraction model
- `--reasoning-effort none` to disable reasoning configuration

## Notes

- The code excludes exact case-name matches from retrieved examples so the model does not simply copy labels from the reference CSV.
- The default paths are already wired to:
  - `/Users/bhuvaneshperumal/Desktop/RA project/cases.csv`
  - `/Users/bhuvaneshperumal/Desktop/RA project/Files 1-200.ZIP`
- If you want higher throughput later, the next upgrade would be batching or a persistent vector-store strategy instead of one temporary store per PDF.

## References

- OpenAI retrieval guide: [platform.openai.com/docs/guides/retrieval](https://platform.openai.com/docs/guides/retrieval)
- Responses API migration guide for structured outputs: [platform.openai.com/docs/guides/responses-vs-chat-completions](https://platform.openai.com/docs/guides/responses-vs-chat-completions)
- GPT-5.1 model page: [platform.openai.com/docs/models/gpt-5.1](https://platform.openai.com/docs/models/gpt-5.1/)
- GPT-5 mini model page: [platform.openai.com/docs/models/gpt-5-mini](https://platform.openai.com/docs/models/gpt-5-mini)
