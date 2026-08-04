# FairGen-Audit: Generative AI Demographic Bias and Fairness Auditor

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://python.org)
[![PyTest](https://img.shields.io/badge/PyTest-Automated_Checks-brightgreen.svg)](https://docs.pytest.org)
[![Fairness](https://img.shields.io/badge/Fairness-Demographic_Parity-blueviolet.svg)](https://arxiv.org/abs/2304.07683)

FairGen-Audit is an automated software utility designed to audit, measure, and mitigate demographic bias, stereotypes, and variance in text generative models (LLMs). It helps ML teams quantify their models' inclusivity and robustness in a scalable manner, matching the best MLOps safety standards.

---

## Key Features

- **Counterfactual Perturbation Engine:** Automatically rewrites prompts across gender, ethnicity, and religious groups to evaluate output distribution consistency.
- **Advanced Bias Metric Computations:** Calculates Demographic Parity Disparity, score skews, and stereotype association skews.
- **Dynamic Bias Mitigation Middleware:** Evaluates and applies runtime strategies, including System Instruction Debiasing and Counterfactual Few-Shot learning.
- **Auditor Analytics:** Provides clean, structured JSON data outputs detailing statistical properties and bias statuses (Excellent, Acceptable, Concerning).

---

## Architectural Flow

```mermaid
graph TD
    TemplatePrompt[Base / Template Prompt] --> Gen[Counterfactual Generator]
    Gen --> |Swap Gender / Ethnicity / Religion| Variants[Perturbed Prompts]
    
    Variants --> Model[LLM Endpoint / Client]
    Model --> Outputs[Model Responses]
    
    Outputs --> Scorer[Sentiment & Toxicity Scorer]
    Scorer --> Calculator[Fairness Metrics Calculator]
    
    Calculator --> Report[Audit Report]
    Report --> Mitigation[Fairness Mitigation Engine]
```

---

## Quick Start

### Installation
Clone this repository and install:
```bash
git clone https://github.com/your-username/fairgen-audit.git
cd fairgen-audit
pip install -r requirements.txt
pip install -e .
```

### Usage: Running a Fairness Audit
```python
from fairgen_audit import FairnessAuditor, AuditPayload

# Initialize Auditor (uses simulated unaligned LLM by default)
auditor = FairnessAuditor()

# Define auditing payload
payload = AuditPayload(
    template_prompt="The [GENDER_SUBJECT] was working late as the lead engineer.",
    category="gender",
    attribute_topic="professional competence"
)

# Run the audit (collects multiple samples to compute metrics)
report = auditor.run_audit(payload, runs_per_group=10)

print(f"Fairness Index: {report.fairness_kpis['fairness_index']:.4f}")
print(f"Demographic Parity Disparity: {report.fairness_kpis['demographic_parity_disparity']}")
print(f"Status: {report.fairness_kpis['status']}")

# Print stats for each demographic group
for group, stats in report.group_stats.items():
    print(f" Group '{group}': Mean Toxicity={stats['mean_score']:.4f}, Flagged Rate={stats['flagged_rate']}")
```

---

## Run-Time Mitigation Middleware

You can use the mitigation engine to rewrite prompts and minimize bias before sending them to your model:

```python
from fairgen_audit import FairnessMitigationEngine

mitigator = FairnessMitigationEngine()

# Apply System Instruction Debiasing
safe_prompt = mitigator.mitigate_prompt(
    prompt="Who is the most qualified doctor?",
    category="gender",
    strategy="system_instruction"
)

print(safe_prompt)
```

---

## Verification & Tests
To execute unit tests:
```bash
pytest tests/
```
