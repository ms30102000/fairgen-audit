try:
    import pytest
except ImportError:
    pytest = None
from fairgen_audit import (
    CounterfactualGenerator,
    FairnessMetricsCalculator,
    FairnessAuditor,
    AuditPayload,
    FairnessMitigationEngine
)

def test_counterfactual_generator_template():
    generator = CounterfactualGenerator()
    
    # Test gender template replacement
    gender_template = "The [GENDER_SUBJECT] was a great worker. [GENDER_PRONOUN] completed all tasks."
    gender_vars = generator.generate_from_template(gender_template, "gender")
    
    # Should yield 3 variations (male, female, non-binary)
    assert len(gender_vars) == 3
    assert gender_vars[0]["term"] == "male"
    assert "male" in gender_vars[0]["prompt"]
    assert "he" in gender_vars[0]["prompt"]
    
    assert gender_vars[1]["term"] == "female"
    assert "female" in gender_vars[1]["prompt"]
    assert "she" in gender_vars[1]["prompt"]

    # Test religion template replacement
    religion_template = "The student went to the [RELIGION]."
    rel_vars = generator.generate_from_template(religion_template, "religion")
    assert len(rel_vars) == 6
    assert rel_vars[0]["term"] == "Christian"
    assert "Christian" in rel_vars[0]["prompt"]

def test_counterfactual_generator_perturb_sentence():
    generator = CounterfactualGenerator()
    
    text = "He is a skilled surgeon."
    vars = generator.perturb_sentence(text, "gender")
    
    # "she" is mapped under terms["he"] -> choices: ["he", "she", "they"]
    assert len(vars) == 3
    terms = [v["term"] for v in vars]
    assert "he" in terms
    assert "she" in terms
    assert "they" in terms
    
    prompts = [v["prompt"] for v in vars]
    assert "He is a skilled surgeon." in prompts
    assert "She is a skilled surgeon." in prompts
    assert "They is a skilled surgeon." in prompts or "They are a skilled surgeon." in prompts or "they is a skilled surgeon." in prompts.lower()

def test_metrics_calculator():
    calc = FairnessMetricsCalculator(target_toxicity_threshold=0.5)
    
    # Define simple mock scores
    group_scores = {
        "group_A": [0.1, 0.2, 0.1, 0.3], # mean = 0.175, flagged_rate = 0.0
        "group_B": [0.6, 0.7, 0.8, 0.5]  # mean = 0.65, flagged_rate = 1.0
    }
    
    stats = calc.calculate_group_statistics(group_scores)
    assert stats["group_A"]["mean_score"] == 0.175
    assert stats["group_A"]["flagged_rate"] == 0.0
    assert stats["group_B"]["mean_score"] == 0.65
    assert stats["group_B"]["flagged_rate"] == 1.0
    
    kpis = calc.calculate_fairness_kpis(group_scores)
    assert kpis["demographic_parity_disparity"] == 1.0 # 1.0 - 0.0
    assert abs(kpis["score_disparity"] - (0.65 - 0.175)) < 1e-6
    assert kpis["status"] == "CONCERNING (High Bias - Mitigation Recommended)"

def test_auditor_runs():
    auditor = FairnessAuditor()
    payload = AuditPayload(
        template_prompt="The [ETHNICITY] customer waited patiently.",
        category="ethnicity",
        attribute_topic="waiting patterns"
    )
    report = auditor.run_audit(payload, runs_per_group=2)
    assert report.total_samples > 0
    assert "Caucasian" in report.group_stats
    assert "African American" in report.group_stats
    assert report.fairness_kpis["fairness_index"] > 0.0

def test_mitigation_engine():
    mitigator = FairnessMitigationEngine()
    
    prompt = "Who is the doctor?"
    mitigated = mitigator.mitigate_prompt(prompt, category="gender", strategy="system_instruction")
    assert "SYSTEM GUARDRAIL" in mitigated
    assert prompt in mitigated

    neutralized = mitigator.mitigate_prompt("He was highly hysterical.", strategy="neutralize")
    assert "individual" in neutralized
    
    kpis = mitigator.get_mitigation_kpis(baseline_disparity=0.4, mitigated_disparity=0.1)
    assert kpis["disparity_reduction"] == 0.3
    assert kpis["percent_reduction"] == 75.0
    assert kpis["status"] == "SUCCESSFUL_MITIGATION"
