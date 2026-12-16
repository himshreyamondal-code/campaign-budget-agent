# 📊 Campaign Budget Agent

**An LLM-driven agent that recommends which ads to fund, where to run them, and how to split each client's budget.**

Built for **HackerRank Orchestrate · December-26 Edition** ("Are the Campaigns Working?").

---

## 🎯 Problem

An agency manages 30 client campaigns. Each campaign has several ads, and each ad can have different copy, image, or video variants. Every client has:

- a fixed **budget**
- a **primary metric** to improve
- a **guardrail metric** to protect (for example, returns at or below 8%, or cost per download within a limit)

The agent decides where the next dollar goes. When the evidence doesn't support spending, it **leaves budget unallocated** and explains what would change the plan.

---

## ✨ What the Agent Does

- Ranks ads by **cost per outcome** and **net return**
- Enforces **eligibility**, **scope caps**, and **leftover budget rules**
- Respects the client's guardrail metric when allocating
- Retrieves the client brief, queries performance, and inspects creative details before deciding
- Uses comparisons where relevant, or proposes what to test next
- Recommends creative edits or tests when useful
- Uses exact `Decimal` arithmetic (`ROUND_HALF_UP`) so budgets add up correctly

---

## 📁 Repository Structure

```
.
├── code/
│   ├── agent.py            # LLM-driven agent and its five function tools
│   ├── tools.py            # CampaignData and CampaignTools (data access + tool logic)
│   ├── evaluator.py        # Evaluation workflow for the whole agent
│   └── requirements.txt    # Python dependencies
├── output.csv              # Agent predictions for all requests
├── README.md
├── LICENSE
└── .gitignore
```

> The input dataset (`marketing_requests.csv`) and media files are provided by the challenge and are not stored in this repo.

---

## 🏗️ How It Works

1. **Read** each request from `marketing_requests.csv`.
2. **Retrieve evidence** through the agent's function tools: client brief, ad performance, and creative details.
3. **Reason** with the LLM over the retrieved evidence to compare ads and build a plan.
4. **Validate** the plan against budget, eligibility, scope caps, and the guardrail metric.
5. **Write** one row per request to `output.csv`.

### Output columns

| Column | Meaning |
|--------|---------|
| `case_id` | Request identifier |
| `allocations_json` | Which ads get funded, where, and how much |
| `unallocated_budget_usd` | Budget intentionally left unspent |
| `decision_metrics_json` | Metrics behind the decision |
| `comparisons_json` | Comparisons used to support claims |
| `evidence_refs_json` | References to the evidence retrieved |
| `rationale` | Plain-language explanation |
| `creative_recommendations_json` | Suggested creative edits or tests |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- An OpenAI API key

### Install

```bash
git clone https://github.com/himshreyamondal-code/campaign-budget-agent.git
cd campaign-budget-agent
pip install -r code/requirements.txt
```

### Configure

Set your API key as an environment variable. Never commit it.

```bash
# macOS / Linux
export OPENAI_API_KEY="your_key_here"

# Windows (PowerShell)
$env:OPENAI_API_KEY="your_key_here"
```

### Run the agent

```bash
python code/agent.py   # CHECK: adjust if you pass input/output arguments
```

### Run the evaluator

```bash
python code/evaluator.py   # CHECK: adjust if needed
```

---

## ✅ Evaluation

`evaluator.py` checks the whole agent, not only the final answer:

- **Evidence:** did the agent retrieve what it needed before deciding?
- **Comparisons:** do the comparisons support the claims made?
- **Constraints:** does the final plan stay within the client's budget and limits?

---

## 🧠 Design Decisions

- **Evidence before decisions.** The agent retrieves data first, then plans.
- **No hardcoded answers.** Decisions come from LLM reasoning over retrieved data, not test labels or file-specific rules.
- **Abstain when unsure.** Unallocated budget is a valid, often correct outcome.
- **Exact money math.** `Decimal` avoids floating-point rounding errors.

---

## 🔮 Future Work

- Confidence intervals on ad-level comparisons
- Power analysis for proposed A/B tests
- Multi-period budget pacing

---

## 📄 License

MIT. See [LICENSE](./LICENSE).
