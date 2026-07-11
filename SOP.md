# SOP: Lead Enrichment & Auto-Drafting Tool

**Owner:** AI Operations & Automation Specialist
**Tool:** `lead_enrichment_tool.py`
**Last generated:** 2026-07-11 02:31
**Default LLM provider:** mock (no API key required)

## 1. Purpose

This automation removes the manual work of researching a lead's pain point,
scoring how worth pursuing it is, and drafting a personalized cold outreach
email. It turns a raw list of leads into a prioritized, ready-to-send
pipeline in seconds.

## 2. Process Overview

1. **Input** - Leads are loaded from a CSV file (`leads.csv`) with columns:
   `name, company, role, pain_point`. A built-in mock dataset is used if no
   CSV is provided, so the tool can run as a live demo.
2. **Concurrent enrichment** - Each lead is sent to an LLM (Claude or
   OpenAI) *in parallel* (bounded thread pool, default 4 workers) with a
   structured prompt that returns, as JSON:
   - `priority_score` (1-10) and `segment` (Hot/Warm/Cold)
   - `reasoning` for that score
   - a personalized `subject` + `body` for the outreach email
3. **Reliability** - Each API call is retried (2 retries, backoff) on
   failure. Failed leads are marked `status="failed"` and included in the
   output rather than silently dropped, so nothing falls through the cracks.
4. **Output** - Results are written to:
   - `output/enriched_leads.csv` - full structured data per lead
   - `output/emails/<lead_name>.txt` - one ready-to-send email per lead
   - `output/dashboard.html` - a visual report of every lead ranked by
     priority, with the email draft expandable per card
   - `output/run_report.json` - run metrics (success rate, runtime, segment
     breakdown) for tracking automation performance over time
5. **Documentation** - This SOP is regenerated automatically every run.

## 3. How to Run

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY="your-key-here"      # or OPENAI_API_KEY
python lead_enrichment_tool.py --provider anthropic --leads leads.csv
```

No API key? Run the fully offline demo mode:

```bash
python lead_enrichment_tool.py --provider mock
```

Then open `output/dashboard.html` in any browser.

## 4. Configuration Options

| Flag | Description | Default |
|---|---|---|
| `--provider` | `anthropic`, `openai`, or `mock` | `anthropic` |
| `--leads` | Path to input CSV | built-in mock leads |
| `--output-dir` | Where results are saved | `output/` |
| `--model` | Override the default model name | provider default |
| `--workers` | Concurrent requests in flight | `4` |

## 5. Extending This Automation

- **Swap the data source:** replace `load_leads_from_csv` with a CRM
  connector (HubSpot, Salesforce, Google Sheets).
- **Auto-send:** pipe Hot-segment emails into an email API (Gmail, SendGrid)
  behind a manual approval step.
- **Multi-touch sequences:** ask the LLM for a 3-email follow-up sequence
  instead of a single email.
- **Swap providers:** `LLMProvider` is an abstract base class -- adding a
  new vendor is a one-class change, no other code touched.

## 6. Error Handling & Failure Modes

- Missing API key -> clear `RuntimeError` raised before any API calls.
- Malformed CSV -> required columns validated up front, descriptive error.
- Malformed LLM response -> validated against required JSON keys, retried
  automatically.
- API call failure -> retried with backoff; if still failing, that lead is
  marked `failed` in the CSV/dashboard and the run continues for every
  other lead so one bad response never blocks the batch.
