#!/usr/bin/env python3
"""
Lead Enrichment & Auto-Drafting Tool
=====================================

Reads a list of raw leads (Name, Company, Role, Pain Point), uses an LLM
(Claude or OpenAI) to analyze each pain point, scores/segments the lead by
outreach priority, and drafts a personalized, professional outreach email.

Leads are processed concurrently for speed, results are saved as CSV +
individual email drafts, a polished HTML dashboard report is generated for
easy review, and a Markdown SOP is auto-written documenting the process.

Run `python lead_enrichment_tool.py --help` for usage.

Author: (your name here)
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("lead_enrichment")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class Lead:
    """A single raw lead record."""
    name: str
    company: str
    role: str
    pain_point: str


@dataclass
class EnrichedLead:
    """A lead plus its generated outreach email, score, and segment."""
    name: str
    company: str
    role: str
    pain_point: str
    email_subject: str
    email_body: str
    priority_score: int          # 1-10, how urgent/valuable this lead is
    segment: str                 # "Hot" | "Warm" | "Cold"
    reasoning: str                # one-line explanation of the score
    generated_by: str            # which provider/model produced the draft
    seconds_taken: float = field(default=0.0)
    status: str = "ok"           # "ok" | "failed"


# ---------------------------------------------------------------------------
# Loading leads
# ---------------------------------------------------------------------------
def load_leads_from_csv(path: Path) -> list[Lead]:
    """Load leads from a CSV file with columns: name, company, role, pain_point."""
    leads: list[Lead] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"name", "company", "role", "pain_point"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")
        for row in reader:
            leads.append(
                Lead(
                    name=row["name"].strip(),
                    company=row["company"].strip(),
                    role=row["role"].strip(),
                    pain_point=row["pain_point"].strip(),
                )
            )
    return leads


MOCK_LEADS = [
    Lead("Sarah Mitchell", "BrightPath Logistics", "Operations Director",
         "Our dispatch team spends 3+ hours a day manually re-entering "
         "shipment data across two systems, causing delays and errors"),
    Lead("James Okafor", "Verdant Foods Co", "Head of Marketing",
         "We can't keep up with personalizing outreach to wholesale buyers "
         "so most leads go cold before anyone follows up"),
    Lead("Priya Nair", "ClearScope Legal", "Managing Partner",
         "Client intake is all manual paperwork and it takes days before a "
         "new case actually gets assigned to an attorney"),
]


# ---------------------------------------------------------------------------
# LLM provider abstraction
# ---------------------------------------------------------------------------
PROMPT_TEMPLATE = """You are a top-performing B2B sales development rep. Analyze the lead \
below and produce TWO things: (1) an outreach-priority assessment, and (2) a \
personalized cold outreach email.

Lead details:
- Name: {name}
- Company: {company}
- Role: {role}
- Pain point: {pain_point}

For the priority assessment:
- priority_score: integer 1-10. How urgent/high-value is this lead based on how \
costly or painful their problem sounds and how senior their role is?
- segment: one of "Hot", "Warm", "Cold" (Hot = 8-10, Warm = 5-7, Cold = 1-4)
- reasoning: ONE short sentence explaining the score

For the email:
- Reference their specific pain point in your own words (don't just repeat it verbatim)
- Briefly suggest how automation/AI could realistically help with that specific problem
- Keep it under 150 words, friendly but professional tone, no generic filler
- End with a soft call-to-action (e.g. asking for a 15-minute call)
- Do NOT use placeholder brackets like [Your Name] -- sign off as "Alex" from "NovaOps Automation"

Respond ONLY with valid JSON in this exact format, no other text:
{{"priority_score": <int>, "segment": "<Hot|Warm|Cold>", "reasoning": "<one sentence>", "subject": "<email subject line>", "body": "<full email body>"}}
"""


class LLMProvider:
    """Base class for LLM providers used to score leads and draft emails."""

    name = "base"

    def analyze_and_draft(self, lead: Lead) -> dict:
        """Return a dict with priority_score, segment, reasoning, subject, body."""
        raise NotImplementedError

    def _prompt_for(self, lead: Lead) -> str:
        return PROMPT_TEMPLATE.format(
            name=lead.name,
            company=lead.company,
            role=lead.role,
            pain_point=lead.pain_point,
        )

    @staticmethod
    def _parse_json_response(raw_text: str) -> dict:
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            cleaned = cleaned.replace("json\n", "", 1).replace("json", "", 1)
        data = json.loads(cleaned)
        required_keys = {"priority_score", "segment", "reasoning", "subject", "body"}
        if not required_keys.issubset(data.keys()):
            raise ValueError(f"Response missing keys: {required_keys - data.keys()}")
        return data


class AnthropicProvider(LLMProvider):
    """Scores leads and drafts emails using the Claude API (Anthropic)."""

    name = "anthropic"

    def __init__(self, model: Optional[str] = None):
        import anthropic
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model or os.environ.get("CLAUDE_MODEL", "claude-sonnet-5")

    def analyze_and_draft(self, lead: Lead) -> dict:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=600,
            messages=[{"role": "user", "content": self._prompt_for(lead)}],
        )
        raw_text = "".join(
            block.text for block in response.content if block.type == "text"
        )
        return self._parse_json_response(raw_text)


class OpenAIProvider(LLMProvider):
    """Scores leads and drafts emails using the OpenAI API."""

    name = "openai"

    def __init__(self, model: Optional[str] = None):
        import openai
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY environment variable is not set.")
        self.client = openai.OpenAI(api_key=api_key)
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    def analyze_and_draft(self, lead: Lead) -> dict:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": self._prompt_for(lead)}],
            max_tokens=600,
        )
        raw_text = response.choices[0].message.content
        return self._parse_json_response(raw_text)


class MockProvider(LLMProvider):
    """
    Template + heuristic-based fallback that requires no API key at all.

    Lets the whole pipeline (including scoring) run end-to-end as a live
    demo -- e.g. in an interview -- with no API access or cost.
    """

    name = "mock (no API key required)"

    URGENCY_KEYWORDS = ["days", "hours", "manual", "costly", "downtime", "missed", "cold"]
    SENIOR_ROLES = ["director", "partner", "head", "manager", "lead", "chief", "vp"]

    def analyze_and_draft(self, lead: Lead) -> dict:
        text = lead.pain_point.lower()
        role = lead.role.lower()

        score = 4
        score += sum(1 for kw in self.URGENCY_KEYWORDS if kw in text)
        if any(r in role for r in self.SENIOR_ROLES):
            score += 2
        score = max(1, min(10, score))

        segment = "Hot" if score >= 8 else "Warm" if score >= 5 else "Cold"
        reasoning = (
            f"Pain point mentions manual/costly friction and role ({lead.role}) "
            f"suggests decision-making influence."
        )

        subject = f"A quick idea for {lead.company}'s workflow"
        body = (
            f"Hi {lead.name.split()[0]},\n\n"
            f"I came across {lead.company} and noticed a challenge a lot of "
            f"{lead.role.lower()}s run into: {lead.pain_point.lower()}. "
            f"Teams we've worked with usually solve this with a lightweight "
            f"automation layer that removes the manual steps and lets your "
            f"team focus on higher-value work instead.\n\n"
            f"Would you be open to a quick 15-minute call this week to see "
            f"if something similar could work for {lead.company}?\n\n"
            f"Best,\nAlex\nNovaOps Automation"
        )
        return {
            "priority_score": score,
            "segment": segment,
            "reasoning": reasoning,
            "subject": subject,
            "body": body,
        }


def get_provider(name: str, model: Optional[str]) -> LLMProvider:
    if name == "anthropic":
        return AnthropicProvider(model)
    if name == "openai":
        return OpenAIProvider(model)
    if name == "mock":
        return MockProvider()
    raise ValueError(f"Unknown provider: {name}")


# ---------------------------------------------------------------------------
# Core pipeline (concurrent, with retries)
# ---------------------------------------------------------------------------
def _process_one_lead(lead: Lead, provider: LLMProvider, max_retries: int) -> EnrichedLead:
    """Run a single lead through the provider, with retry + timing."""
    start = time.time()
    last_error: Optional[Exception] = None
    result: Optional[dict] = None

    for attempt in range(1, max_retries + 2):
        try:
            result = provider.analyze_and_draft(lead)
            break
        except Exception as exc:  # noqa: BLE001 - any provider error should be retried
            last_error = exc
            log.warning(f"  [{lead.name}] attempt {attempt} failed: {exc}")
            time.sleep(1.5 * attempt)

    elapsed = round(time.time() - start, 2)

    if result is None:
        log.error(f"  [{lead.name}] giving up after {max_retries + 1} attempts: {last_error}")
        return EnrichedLead(
            name=lead.name, company=lead.company, role=lead.role, pain_point=lead.pain_point,
            email_subject="(generation failed)",
            email_body=f"Could not generate an email for this lead. Last error: {last_error}",
            priority_score=0, segment="Unscored",
            reasoning="Generation failed after retries.",
            generated_by=provider.name, seconds_taken=elapsed, status="failed",
        )

    return EnrichedLead(
        name=lead.name, company=lead.company, role=lead.role, pain_point=lead.pain_point,
        email_subject=result["subject"], email_body=result["body"],
        priority_score=int(result["priority_score"]), segment=result["segment"],
        reasoning=result["reasoning"], generated_by=provider.name,
        seconds_taken=elapsed, status="ok",
    )


def enrich_leads(
    leads: list[Lead],
    provider: LLMProvider,
    max_retries: int = 2,
    max_workers: int = 4,
) -> list[EnrichedLead]:
    """
    Run every lead through the LLM provider CONCURRENTLY (bounded thread pool)
    for speed, while preserving the original input order in the output.
    """
    results: list[Optional[EnrichedLead]] = [None] * len(leads)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {
            executor.submit(_process_one_lead, lead, provider, max_retries): i
            for i, lead in enumerate(leads)
        }
        done_count = 0
        for future in as_completed(future_to_index):
            i = future_to_index[future]
            results[i] = future.result()
            done_count += 1
            log.info(f"[{done_count}/{len(leads)}] Done: {results[i].name} "
                      f"-> {results[i].segment} ({results[i].priority_score}/10)")

    return results  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Saving results
# ---------------------------------------------------------------------------
def save_results(enriched: list[EnrichedLead], output_dir: Path) -> None:
    """Save a summary CSV plus one .txt file per lead's drafted email."""
    output_dir.mkdir(parents=True, exist_ok=True)
    emails_dir = output_dir / "emails"
    emails_dir.mkdir(exist_ok=True)

    csv_path = output_dir / "enriched_leads.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(enriched[0]).keys()))
        writer.writeheader()
        for lead in enriched:
            writer.writerow(asdict(lead))
    log.info(f"Saved summary CSV -> {csv_path}")

    for lead in enriched:
        safe_name = lead.name.lower().replace(" ", "_")
        txt_path = emails_dir / f"{safe_name}.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"To: {lead.name} <{lead.company}>\n")
            f.write(f"Priority: {lead.segment} ({lead.priority_score}/10) - {lead.reasoning}\n")
            f.write(f"Subject: {lead.email_subject}\n\n")
            f.write(lead.email_body)
    log.info(f"Saved {len(enriched)} individual email drafts -> {emails_dir}/")


def save_run_report(enriched: list[EnrichedLead], output_dir: Path, provider_name: str, total_seconds: float) -> Path:
    """Save run metrics as JSON -- useful to show measurable impact (speed, success rate)."""
    ok = [l for l in enriched if l.status == "ok"]
    report = {
        "provider": provider_name,
        "total_leads": len(enriched),
        "successful": len(ok),
        "failed": len(enriched) - len(ok),
        "success_rate_pct": round(100 * len(ok) / len(enriched), 1) if enriched else 0,
        "hot_leads": sum(1 for l in enriched if l.segment == "Hot"),
        "warm_leads": sum(1 for l in enriched if l.segment == "Warm"),
        "cold_leads": sum(1 for l in enriched if l.segment == "Cold"),
        "total_runtime_seconds": round(total_seconds, 2),
        "avg_seconds_per_lead": round(total_seconds / len(enriched), 2) if enriched else 0,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    path = output_dir / "run_report.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    log.info(f"Saved run report -> {path}")
    return path


# ---------------------------------------------------------------------------
# HTML dashboard report
# ---------------------------------------------------------------------------
SEGMENT_COLORS = {
    "Hot": "#e5484d",
    "Warm": "#f5a524",
    "Cold": "#3b82f6",
    "Unscored": "#6b7280",
}


def generate_html_report(enriched: list[EnrichedLead], output_dir: Path, provider_name: str) -> Path:
    """Generate a single self-contained HTML dashboard to visually review results."""
    ranked = sorted(enriched, key=lambda l: l.priority_score, reverse=True)
    hot = sum(1 for l in enriched if l.segment == "Hot")
    warm = sum(1 for l in enriched if l.segment == "Warm")
    cold = sum(1 for l in enriched if l.segment == "Cold")
    failed = sum(1 for l in enriched if l.status == "failed")

    def esc(s: str) -> str:
        return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))

    rows = []
    for lead in ranked:
        color = SEGMENT_COLORS.get(lead.segment, "#6b7280")
        rows.append(f"""
        <div class="card">
          <div class="card-top">
            <div>
              <div class="lead-name">{esc(lead.name)}</div>
              <div class="lead-meta">{esc(lead.role)} \u00b7 {esc(lead.company)}</div>
            </div>
            <div class="badge" style="background:{color}22;color:{color};border:1px solid {color}55;">
              {esc(lead.segment)} \u00b7 {lead.priority_score}/10
            </div>
          </div>
          <div class="pain">"{esc(lead.pain_point)}"</div>
          <div class="reasoning">Why: {esc(lead.reasoning)}</div>
          <details>
            <summary>View drafted email</summary>
            <div class="email-box">
              <div class="email-subject">Subject: {esc(lead.email_subject)}</div>
              <div class="email-body">{esc(lead.email_body)}</div>
            </div>
          </details>
        </div>""")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Lead Enrichment Dashboard</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root {{
    --bg: #0b0d12; --surface: #151821; --border: #262b38;
    --text: #e8eaf0; --muted: #9096a8; --accent: #7c9eff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 40px 24px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  .wrap {{ max-width: 880px; margin: 0 auto; }}
  h1 {{ font-size: 22px; margin: 0 0 4px; }}
  .subtitle {{ color: var(--muted); font-size: 13px; margin-bottom: 28px; }}
  .stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 32px; }}
  .stat {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .stat .num {{ font-size: 22px; font-weight: 600; }}
  .stat .label {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 18px 20px; margin-bottom: 14px;
  }}
  .card-top {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; }}
  .lead-name {{ font-size: 16px; font-weight: 600; }}
  .lead-meta {{ font-size: 13px; color: var(--muted); margin-top: 2px; }}
  .badge {{ font-size: 12px; font-weight: 600; padding: 4px 10px; border-radius: 999px; white-space: nowrap; }}
  .pain {{ font-size: 13.5px; color: var(--muted); font-style: italic; margin: 12px 0 6px; }}
  .reasoning {{ font-size: 12.5px; color: var(--accent); margin-bottom: 10px; }}
  details {{ margin-top: 8px; }}
  summary {{
    cursor: pointer; font-size: 13px; color: var(--accent); font-weight: 500;
    padding: 6px 0;
  }}
  .email-box {{
    background: #0d0f16; border: 1px solid var(--border); border-radius: 8px;
    padding: 14px 16px; margin-top: 8px; font-size: 13.5px; line-height: 1.6;
  }}
  .email-subject {{ font-weight: 600; margin-bottom: 8px; }}
  .email-body {{ white-space: pre-wrap; color: var(--muted); }}
  footer {{ text-align: center; color: var(--muted); font-size: 12px; margin-top: 32px; }}
</style>
</head>
<body>
  <div class="wrap">
    <h1>Lead Enrichment Dashboard</h1>
    <div class="subtitle">Generated {time.strftime('%Y-%m-%d %H:%M')} \u00b7 Provider: {esc(provider_name)} \u00b7 Sorted by priority score</div>

    <div class="stats">
      <div class="stat"><div class="num">{len(enriched)}</div><div class="label">Total leads</div></div>
      <div class="stat"><div class="num" style="color:{SEGMENT_COLORS['Hot']}">{hot}</div><div class="label">Hot leads</div></div>
      <div class="stat"><div class="num" style="color:{SEGMENT_COLORS['Warm']}">{warm}</div><div class="label">Warm leads</div></div>
      <div class="stat"><div class="num" style="color:{SEGMENT_COLORS['Cold']}">{cold}</div><div class="label">Cold leads</div></div>
    </div>

    {''.join(rows)}

    <footer>Auto-generated by lead_enrichment_tool.py{f' \u00b7 {failed} lead(s) failed to generate' if failed else ''}</footer>
  </div>
</body>
</html>"""

    path = output_dir / "dashboard.html"
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    log.info(f"Generated HTML dashboard -> {path}")
    return path


# ---------------------------------------------------------------------------
# SOP generation
# ---------------------------------------------------------------------------
def generate_sop(output_dir: Path, provider_name: str) -> Path:
    """Auto-generate a Markdown SOP describing how this automation works."""
    sop_content = f"""# SOP: Lead Enrichment & Auto-Drafting Tool

**Owner:** AI Operations & Automation Specialist
**Tool:** `lead_enrichment_tool.py`
**Last generated:** {time.strftime('%Y-%m-%d %H:%M')}
**Default LLM provider:** {provider_name}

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
"""
    sop_path = output_dir / "SOP.md"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(sop_path, "w", encoding="utf-8") as f:
        f.write(sop_content)
    log.info(f"Generated SOP -> {sop_path}")
    return sop_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lead Enrichment & Auto-Drafting Tool - scores leads and drafts "
        "personalized outreach emails from a list of raw leads using an LLM."
    )
    parser.add_argument("--provider", choices=["anthropic", "openai", "mock"], default="anthropic",
                         help="Which LLM provider to use (default: anthropic). 'mock' needs no API key.")
    parser.add_argument("--leads", type=Path, default=None,
                         help="Path to a CSV of leads (columns: name, company, role, pain_point).")
    parser.add_argument("--output-dir", type=Path, default=Path("output"),
                         help="Directory to write results, dashboard, and SOP to (default: ./output)")
    parser.add_argument("--model", type=str, default=None,
                         help="Override the default model for the chosen provider.")
    parser.add_argument("--workers", type=int, default=4,
                         help="Number of concurrent requests in flight (default: 4)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_start = time.time()

    if args.leads:
        log.info(f"Loading leads from {args.leads}")
        leads = load_leads_from_csv(args.leads)
    else:
        log.info("No --leads file given, using built-in mock leads")
        leads = MOCK_LEADS

    if not leads:
        log.error("No leads to process. Exiting.")
        sys.exit(1)

    try:
        provider = get_provider(args.provider, args.model)
    except RuntimeError as exc:
        log.error(str(exc))
        log.error("Tip: run with --provider mock to try the tool with no API key.")
        sys.exit(1)

    log.info(f"Using provider: {provider.name} | workers: {args.workers} | leads: {len(leads)}")

    enriched = enrich_leads(leads, provider, max_workers=args.workers)
    total_seconds = time.time() - run_start

    save_results(enriched, args.output_dir)
    generate_html_report(enriched, args.output_dir, provider.name)
    save_run_report(enriched, args.output_dir, provider.name, total_seconds)
    generate_sop(args.output_dir, provider.name)

    log.info(f"Done in {total_seconds:.2f}s. Open {args.output_dir}/dashboard.html to review results.")


if __name__ == "__main__":
    main()
