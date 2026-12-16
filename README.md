# 📊 Are the Campaigns Working?

**An AI agent that decides where the next marketing dollar should go.**

Built for **HackerRank Orchestrate · December-26 Edition** (24-hour agent hackathon).

---

## 🎯 The Problem

It's budget review day at a marketing agency. One ad gets the most clicks, another drives more fulfilled orders, and the latest results from a third market are still coming in. Clients want to know **where their next dollar should go**.

Across **30 client campaigns**, each with multiple ads (and each ad with several copy, image, or video variants), every client has:

- A fixed **budget**
- A **primary metric** to improve (e.g. qualified downloads)
- A **guardrail metric** to protect (e.g. returns ≤ 8%, cost per download within a limit)

This agent recommends **which ads to fund, where to run them, and how to split the budget**. It can also suggest a **creative edit or an A/B test**. When the evidence doesn't support spending, it **leaves budget unallocated** and explains what would change the plan.

---

## ✨ Key Features

- 🔍 **Evidence-first reasoning.** Every recommendation is backed by retrieved data, not guesses.
- 🛡️ **Guardrail-aware allocation.** Never trades the protected metric for the primary one.
- 🖼️ **Creative inspection.** Reads copy, images, and video details that could change the decision (VLM-powered).
- 🧪 **Test proposals.** Suggests experiments when comparisons are weak or missing.
- 💤 **Honest abstention.** Unsupported spend stays unallocated, with a clear "what would change this" note.
- ✅ **Built-in evaluator.** Evals check retrieval, comparison validity, and constraint adherence.

---

## 🏗️ Architecture

```
┌────────────────────┐
│ marketing_requests │
│       .csv         │
└─────────┬──────────┘
          ▼
┌─────────────────────────────────────────────┐
│                   AGENT                     │
│                                             │
│   ┌──────────┐ ┌───────────┐ ┌───────────┐  │
│   │  Brief   │ │Performance│ │ Creative  │  │
│   │Retriever │ │  Query    │ │ Inspector │  │
│   └────┬─────┘ └─────┬─────┘ └─────┬─────┘  │
│        └─────────────┼─────────────┘        │
│                      ▼                      │
│            Planner / Reasoner (LLM)         │
│   comparisons → claims → budget split       │
└─────────────────────┬───────────────────────┘
                      ▼
              ┌──────────────┐        ┌────────────────┐
              │  output.csv  │───────▶│   EVALUATOR    │
              └──────────────┘        │ evidence · logic│
                                      │ · constraints   │
                                      └────────────────┘
```

### Agent tools

| Tool | Purpose |
|------|---------|
| `get_client_brief` | Retrieves the client's goal, budget, primary metric, and guardrail |
| `query_performance` | Queries ad/variant performance across channels and markets |
| `inspect_creative` | Examines copy, image, and video assets for decision-relevant details |
| `propose_test` | Suggests an experiment when evidence is insufficient or comparisons are unfair |

### Evaluator

The evaluation workflow scores the **whole agent**, not only the final answer:

1. **Evidence retrieved.** Did the agent pull the right data before deciding?
2. **Comparison validity.** Do comparisons support the claims made (comparable spend, sample size, time window, market)?
3. **Constraint adherence.** Does the final plan stay within budget and respect the guardrail metric?

---

## 📁 Repository Structure

```
.
├── code/
│   ├── agent/            # Agent loop, planner, prompts
│   ├── tools/            # Brief, performance, and creative tools
│   ├── evaluator/        # Eval suite and scoring
│   ├── main.py           # Runs all requests → output.csv
│   └── requirements.txt
├── dataset/
│   ├── marketing_requests.csv
│   └── media/            # Local images / video assets
├── problem_statement.md  # Exact output.csv schema
├── output.csv            # Generated predictions
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- An API key for your chosen LLM / VLM provider

### Installation

```bash
git clone <your-repo-url>
cd <your-repo-name>

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r code/requirements.txt
```

### Configuration

```bash
cp .env.example .env
# then add your API key(s):
# LLM_API_KEY=your_key_here
```

### Run the agent

```bash
python code/main.py \
  --input dataset/marketing_requests.csv \
  --output output.csv
```

### Run the evaluations

```bash
python code/evaluator/run_evals.py
```

---

## 📤 Output

The agent writes `output.csv` following the exact schema defined in [`problem_statement.md`](./problem_statement.md). Each row contains the funding decision, targeting, budget split, and optional creative or test recommendation for one request.

---

## 🧠 Approach & Design Decisions

- **Retrieve before reasoning.** The agent gathers the brief, performance, and creative evidence first, then plans.
- **No hardcoded answers.** There are no test labels, file-specific rules, or regex-only shortcuts. Decisions come from LLM/VLM reasoning over retrieved data.
- **Guardrails as hard constraints.** Candidate allocations that violate the client's limit are rejected before output.
- **Fair comparisons only.** The agent flags mismatched spend levels, tiny samples, and incomplete results (e.g. a market whose data is still arriving) instead of over-trusting them.
- **Abstain when unsure.** Leaving budget unallocated is a valid and often correct outcome.

---

## ✅ Requirements Checklist

- [x] Reads the provided CSV files and local media files
- [x] Produces `output.csv` with the exact schema in `problem_statement.md`
- [x] Includes an evaluation workflow
- [x] No hardcoded test labels or file-specific answers

---

## 📦 Submission Artifacts

1. **Code zip.** The `code/` directory (excluding virtualenvs, `node_modules`, build artifacts, `data/`, and `dataset/`)
2. **Predictions CSV.** The populated `output.csv`
3. **Chat transcript zip.** `log.txt` plus raw agent traces

---

## 🔮 Future Work

- Confidence intervals on ad-level comparisons
- Automated A/B test design with power analysis
- Multi-period budget pacing
- Human-in-the-loop approval for large reallocations

---

## 🙌 Acknowledgements

Built for the **HackerRank Orchestrate** hackathon, December-26 edition.

## 📄 License

MIT. See [LICENSE](./LICENSE).
