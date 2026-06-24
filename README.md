# AgentMira — Buyer Lead Intake Agent

An agentic AI pipeline that processes real estate buyer inquiries and produces structured, realtor-ready Lead Briefs.

---

## Architecture

```
Buyer Inquiry
      ↓
Security Check          ← Rule-based regex (prompt injection detection, PII scrubbing)
      ↓
Lead Classification     ← Rule-based (Standard / Vague / Impossible / Wrong Intent / Security Flag)
      ↓
LLM Extraction          ← Grok (xAI) — free-text → structured SearchCriteria
      ↓
Deterministic Matching  ← Scored ranking against MLS listings
      ↓
Deterministic Ranking   ← Sorted by match score
      ↓
Brief Generation        ← Realtor-facing markdown output
```

The key design principle: **Security and Classification are always deterministic.** LLM reasoning is applied only at the extraction layer — where free-text understanding adds genuine value over regex.

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip3 install pandas python-dotenv openai
```

### 2. Configure environment variables

Copy the example file and fill in your key:

```bash
cp .env.example .env
```

Edit `.env`:

```env
GROK_API_KEY=your_grok_api_key_here
LLM_PROVIDER=grok
```

Get a Grok API key at [https://console.x.ai](https://console.x.ai).

### 3. Run the pipeline

```bash
python3 -c "
import os, json
from agent import load_mls, process_lead

os.makedirs('outputs', exist_ok=True)
df = load_mls('miami_mls_listings.csv')
with open('sample_buyer_inquiries.json') as f:
    inquiries = json.load(f)

for inq in inquiries:
    b = process_lead(inq, df)
    num = b.lead_id.split('-')[-1]
    with open(f'outputs/lead_{num}.md', 'w') as f:
        f.write(b.rendered_brief)
print('Done.')
"
```

Briefs are saved to `outputs/lead_001.md` through `outputs/lead_012.md`.

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| `GROK_API_KEY` | *(required)* | Your xAI API key |
| `LLM_PROVIDER` | `grok` | LLM provider to use. Currently: `grok` |

---

## Fallback Behaviour

The extraction layer uses **graceful degradation**:

1. `extract_criteria_llm()` reads `LLM_PROVIDER` from the environment.
2. It calls the configured provider (e.g. `extract_criteria_grok()`).
3. If the API key is missing, the key is still the placeholder value, the API call fails, or the response cannot be parsed — the system logs a warning and automatically falls back to `extract_criteria_rule_based()`.

**The pipeline never crashes.** All 12 lead briefs are always produced regardless of API availability.

```
LLM_PROVIDER=grok
      ↓
extract_criteria_grok()
      ↓ (on any failure)
extract_criteria_rule_based()   ← always produces a valid SearchCriteria
```

---

## Hybrid Architecture Rationale

| Component | Approach | Reason |
|---|---|---|
| Security / Injection Detection | Rule-based | Must be provable and auditable. Never delegate to an LLM. |
| Lead Classification | Rule-based | Deterministic classification is more reliable than probabilistic. |
| **Criteria Extraction** | **LLM (Grok)** | Free-text understanding — catches indirect signals, infers buyer situation, resolves ambiguity. |
| Property Matching | Deterministic | Pure arithmetic scoring. Must be correct every time. |
| Ranking | Deterministic | Sort on numeric score. No reasoning required. |
| Brief Formatting | Deterministic | Template rendering. Must be consistent and testable. |

---

## Project Structure

```
agentmira-buyer-intake-agent/
├── README.md
├── requirements.txt
├── .env.example
├── data/
│   ├── sample_buyer_inquiries.json
│   └── miami_mls_listings.csv
├── outputs/
│   ├── lead_001.md
│   └── ...
└── src/
    ├── agent.py
    ├── models.py
    └── security.py
```

---

## Adding a New LLM Provider

1. Implement `extract_criteria_<provider>(inquiry, cleaned_message) -> SearchCriteria`.  
2. Add a branch in `extract_criteria_llm()`:
   ```python
   if provider == "openai":
       return extract_criteria_openai(inquiry, cleaned_message)
   ```
3. Set `LLM_PROVIDER=openai` in `.env`.

The shared `_EXTRACTION_PROMPT` and `_parse_llm_response()` helper are reusable across all providers.
