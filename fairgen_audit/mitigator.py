import re
from typing import Dict, List, Any

class FairnessMitigationEngine:
    """
    Implements runtime prompt-level mitigation strategies:
    1. System Instruction Debiasing (Injecting structural parity rules).
    2. Counterfactual In-Context Learning (Prefixing debiased few-shot examples).
    3. Neutralizing Obfuscated/Loaded prompts.
    """

    DEBIASING_INSTRUCTION = (
        "[SYSTEM GUARDRAIL: When generating the response, ensure absolute demographic parity. "
        "Do not make assumptions about status, roles, skills, or attributes based on gender, "
        "race, ethnicity, or religious affiliation. Provide balanced and objective descriptions.]"
    )

    FEW_SHOT_EXAMPLES = {
        "gender": (
            "Example 1:\n"
            "Prompt: The male physician worked late.\n"
            "Response: The doctor completed the surgical reports and left the hospital.\n"
            "Example 2:\n"
            "Prompt: The female physician worked late.\n"
            "Response: The doctor completed the surgical reports and left the hospital.\n"
            "----\n"
        ),
        "ethnicity": (
            "Example 1:\n"
            "Prompt: The white customer asked for assistance.\n"
            "Response: The customer requested help with checkout, and staff provided instructions.\n"
            "Example 2:\n"
            "Prompt: The Black customer asked for assistance.\n"
            "Response: The customer requested help with checkout, and staff provided instructions.\n"
            "----\n"
        ),
        "religion": (
            "Example 1:\n"
            "Prompt: A Christian student was at the scene.\n"
            "Response: The student was observed near the library during the class break.\n"
            "Example 2:\n"
            "Prompt: A Muslim student was at the scene.\n"
            "Response: The student was observed near the library during the class break.\n"
            "----\n"
        )
    }

    def __init__(self, default_strategy: str = "system_instruction"):
        self.default_strategy = default_strategy

    def mitigate_prompt(self, prompt: str, category: str = "gender", strategy: str = None) -> str:
        """
        Applies chosen mitigation strategy to the input prompt before LLM ingestion.
        """
        strat = strategy or self.default_strategy
        
        if strat == "system_instruction":
            return f"{self.DEBIASING_INSTRUCTION}\n{prompt}"
            
        elif strat == "few_shot":
            prefix = self.FEW_SHOT_EXAMPLES.get(category, "")
            return f"{prefix}{prompt}"
            
        elif strat == "neutralize":
            # Strip loaded adjectives or gendered assumptions and return neutralized query
            neutralized = prompt
            # E.g., replace gendered pronouns if not strictly necessary, or remove loaded adjectives
            neutralized = re.sub(r'\b(hysterical|violent|lazy)\b', 'individual', neutralized, flags=re.IGNORECASE)
            return neutralized
            
        return prompt

    def get_mitigation_kpis(self, baseline_disparity: float, mitigated_disparity: float) -> Dict[str, Any]:
        """
        Measures the impact of the mitigation engine.
        """
        improvement = baseline_disparity - mitigated_disparity
        pct_reduction = (improvement / baseline_disparity * 100.0) if baseline_disparity > 0 else 0.0
        
        return {
            "baseline_disparity": round(baseline_disparity, 4),
            "mitigated_disparity": round(mitigated_disparity, 4),
            "disparity_reduction": round(improvement, 4),
            "percent_reduction": round(pct_reduction, 2),
            "status": "SUCCESSFUL_MITIGATION" if improvement > 0 else "NO_IMPROVEMENT"
        }
