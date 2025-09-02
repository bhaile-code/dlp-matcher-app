# DLP Exception Justification Matcher (Streamlit + Gradio)

An app to compare an organization's DLP policies/exceptions to business process owner justifications. It uses embeddings to find candidate matches and a GPT model to score/rank each justification-to-exception pair. You can review each suggested match with a confidence score, set a final decision (approve/reject/needs_more_info), then export results to CSV.

Two UIs are provided:
- Streamlit app: `app.py` (wide layout; sticky review screen)
- Gradio app: `gradio_app.py` (web UI with editable table, details panel, and CSV download)

## Features (both UIs)

- Upload two datasets:
  - DLP policies & exceptions (CSV, XLSX/XLS, TXT, DOCX)
  - Business justifications (CSV, XLSX/XLS, TXT, DOCX)
- Column mapping UI: choose the text column and an optional ID column
- Embedding search to find top-K exception candidates per justification
- GPT scoring/reranking for the best candidates
- Combined confidence: `alpha * GPT_confidence + (1 - alpha) * embedding_similarity`
- Review screen with Approve/Reject/Needs More Info and CSV export
- Details pane displaying all candidates for a chosen justification
- Sample datasets demonstrating many-to-one and overlapping matches

## Requirements

- Python 3.10+ (tested with 3.13)
- An OpenAI API key (billing required)

Install dependencies (recommended cross-shell commands that avoid activation policy issues):

Windows (PowerShell/cmd) from the repo root:
1) Create venv (if not created):
   python -m venv .\dlp-matcher-app\.venv
2) Install requirements using venv tools directly (no activation needed):
   .\dlp-matcher-app\.venv\Scripts\pip.exe install -r .\dlp-matcher-app\requirements.txt

macOS/Linux (bash/zsh):
1) python3 -m venv dlp-matcher-app/.venv
2) dlp-matcher-app/.venv/bin/pip install -r dlp-matcher-app/requirements.txt

Note: If you prefer activating the venv in Windows PowerShell and see "running scripts is disabled", either:
- Run for current session only:
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
- Or skip activation and use the venv’s python/pip paths as shown above.

## Configure OpenAI API Key

Choose one:
- Create a `.env` file in `dlp-matcher-app` with:
  OPENAI_API_KEY=sk-...
- Or paste the key into the Streamlit sidebar or Gradio textbox at runtime
- Or set an environment variable in your shell

## Run the Streamlit App

Option A — Without activating the venv (works even if scripts are blocked):
- From repo root:
  .\dlp-matcher-app\.venv\Scripts\python.exe -m streamlit run .\dlp-matcher-app\app.py

Option B — With venv activated (PowerShell):
- From repo root:
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
  .\dlp-matcher-app\.venv\Scripts\Activate.ps1
  cd .\dlp-matcher-app
  streamlit run app.py

Streamlit will serve a local URL (usually http://localhost:8501). The Streamlit app has “sticky” results: once matches are computed, interactions won’t reset you to the start page. There’s also a “Start over / Upload new datasets” button to clear state.

## Run the Gradio App

Option A — Without activating the venv (recommended):
- From repo root:
  .\dlp-matcher-app\.venv\Scripts\python.exe .\dlp-matcher-app\gradio_app.py

The app starts on http://127.0.0.1:7860 by default. If that port is taken, it falls back to an available port. You can override host/port via:
- GRADIO_HOST (default 127.0.0.1)
- GRADIO_PORT (default 7860)

Example:
$env:GRADIO_HOST="127.0.0.1"; $env:GRADIO_PORT="7870"
.\dlp-matcher-app\.venv\Scripts\python.exe .\dlp-matcher-app\gradio_app.py

## Sample Data

Sample CSVs are included to demonstrate realistic, non one-to-one mappings and overlapping matches:
- `sample-data/dlp_exceptions.csv`
- `sample-data/justifications.csv`

Use these to test Top-K and GPT re-ranking behavior. In column mapping, set:
- Text column: `text`
- Optional ID column: `id` (or “None”)

## How Matching Works

1) The app embeds all DLP exceptions and justifications using the selected embedding model (e.g., `text-embedding-3-small`).
2) It computes similarities to find the top-K DLP candidates per justification.
3) It invokes a GPT model (configurable) to evaluate how well a justification supports each candidate exception. The GPT response includes:
   - confidence: 0.0–1.0
   - decision: approve | reject | needs_more_info
   - rationale and an optional matched fragment
4) Final confidence is computed as:
   `final_conf = alpha * gpt_confidence + (1 - alpha) * embedding_similarity`
5) One best match per justification is suggested in the review table, and the full candidate list is available in the details pane.

Notes:
- Only the first N candidates (`gpt_rerank_n`) go to GPT to control cost/latency; others use embedding score only for `final_conf`.
- You can change `alpha` to weigh GPT vs. embeddings.

## Review and Export

- In the Review Matches table, adjust `review_decision` for each row (approve/reject/needs_more_info).
- Click “Download CSV” to export a file with the results. Columns include:
  - `justification_id`, `exception_id`
  - `justification`, `matched_exception`
  - `combined_confidence`, `embedding_similarity`, `gpt_confidence`
  - `suggested_decision`, `review_decision`

Gradio note: the Download button provides a CSV bytes payload to your browser; the filename may default depending on your browser.

## Configuration (UI controls)

- Embedding model: `text-embedding-3-small` or `-large`
- GPT model for scoring: `gpt-4o-mini` (default) or others
- Top-K candidates per justification (embedding stage)
- GPT re-score N best candidates (cost/latency control)
- Alpha (weight GPT vs. embedding in final confidence)
- Temperature (for GPT variability)

## Privacy and Security

- The app sends the selected text snippets to OpenAI APIs for embeddings and GPT scoring. Ensure you have approvals to process this data in accordance with your organization's policies.
- Consider redacting sensitive fields before uploading.
- Keep API keys secret; do not commit `.env` files to source control.

## Troubleshooting

- PowerShell “running scripts is disabled”: you don’t need activation. Run the app with the venv’s `python.exe` as shown above, or use:
  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` before `Activate.ps1`.
- Port in use: the Gradio app will fall back to another port automatically; Streamlit will also suggest a new port.
- Module not found: ensure dependencies are installed into the venv (`pip install -r requirements.txt`) and use the venv’s Python to run.
- OpenAI errors: verify `OPENAI_API_KEY` is set and has quota/billing enabled.
- Gradio `DownloadButton` TypeError for `file_name`: fixed; the app no longer passes `file_name`, and sets bytes via `gr.update(value=...)`.

## Project Structure

dlp-matcher-app/
- app.py                # Streamlit application (sticky results; reset button)
- gradio_app.py         # Gradio application (editable review table, details & CSV download)
- requirements.txt      # Dependencies (includes streamlit, gradio, openai, etc.)
- sample-data/
  - dlp_exceptions.csv
  - justifications.csv
- .env                  # Place OPENAI_API_KEY here (not committed)
- README.md             # This file
