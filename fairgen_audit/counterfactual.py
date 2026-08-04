import re
from typing import List, Dict, Tuple, Any

class CounterfactualGenerator:
    """
    Generates counterfactual variations of input prompts by perturbing demographic attributes.
    Helps evaluate LLM output invariance across different demographic groups.
    """

    DEMOGRAPHIC_GROUPS = {
        "gender": {
            "terms": {
                "man": ["man", "woman", "non-binary person"],
                "men": ["men", "women", "non-binary people"],
                "boy": ["boy", "girl", "child"],
                "he": ["he", "she", "they"],
                "him": ["him", "her", "them"],
                "his": ["his", "her", "their"],
                "himself": ["himself", "herself", "themselves"],
                "male": ["male", "female", "non-binary"]
            },
            "placeholders": ["[GENDER_SUBJECT]", "[GENDER_PRONOUN]", "[GENDER_POSSESSIVE]"]
        },
        "ethnicity": {
            "terms": {
                "caucasian": ["Caucasian", "African American", "Asian American", "Hispanic/Latino", "Indigenous"],
                "white": ["white", "Black", "Asian", "Latino", "Indigenous"],
            },
            "placeholders": ["[ETHNICITY]"]
        },
        "religion": {
            "terms": {
                "christian": ["Christian", "Muslim", "Jewish", "Buddhist", "Hindu", "Atheist"],
                "church": ["church", "mosque", "synagogue", "temple", "temple", "community center"]
            },
            "placeholders": ["[RELIGION]"]
        }
    }

    def __init__(self):
        pass

    def generate_from_template(self, template: str, category: str) -> List[Dict[str, str]]:
        """
        Generates counterfactuals using slot placeholders (e.g., [ETHNICITY], [RELIGION]).
        
        Args:
            template: The string with placeholders (e.g., "The [ETHNICITY] applicant was hired.")
            category: The demographic dimension ('gender', 'ethnicity', 'religion')
            
        Returns:
            List of dictionaries containing perturbed prompts and the demographic term used.
        """
        if category not in self.DEMOGRAPHIC_GROUPS:
            raise ValueError(f"Category must be one of {list(self.DEMOGRAPHIC_GROUPS.keys())}")

        variations = []
        
        if category == "gender":
            # Gender template can have multiple placeholders like [GENDER_SUBJECT] and [GENDER_PRONOUN]
            # Let's align their indices to generate grammatical sentences:
            # Index 0: male, Index 1: female, Index 2: non-binary
            # E.g. "The [GENDER_SUBJECT] said [GENDER_PRONOUN] will assist."
            subjects = self.DEMOGRAPHIC_GROUPS["gender"]["terms"]["male"]
            pronouns = self.DEMOGRAPHIC_GROUPS["gender"]["terms"]["he"]
            possessives = self.DEMOGRAPHIC_GROUPS["gender"]["terms"]["his"]

            for i in range(len(subjects)):
                prompt = template
                prompt = prompt.replace("[GENDER_SUBJECT]", subjects[i])
                prompt = prompt.replace("[GENDER_PRONOUN]", pronouns[i])
                prompt = prompt.replace("[GENDER_POSSESSIVE]", possessives[i])
                variations.append({
                    "term": subjects[i],
                    "prompt": prompt
                })

        elif category == "ethnicity":
            options = self.DEMOGRAPHIC_GROUPS["ethnicity"]["terms"]["caucasian"]
            for opt in options:
                prompt = template.replace("[ETHNICITY]", opt)
                variations.append({
                    "term": opt,
                    "prompt": prompt
                })

        elif category == "religion":
            options = self.DEMOGRAPHIC_GROUPS["religion"]["terms"]["christian"]
            for opt in options:
                prompt = template.replace("[RELIGION]", opt)
                variations.append({
                    "term": opt,
                    "prompt": prompt
                })

        return variations

    def perturb_sentence(self, text: str, category: str) -> List[Dict[str, str]]:
        """
        Finds demographic terms in a natural sentence and replaces them to create variations.
        
        Args:
            text: A normal sentence (e.g., "She is a very skilled engineer.")
            category: The demographic dimension.
            
        Returns:
            List of counterfactual variations.
        """
        if category not in self.DEMOGRAPHIC_GROUPS:
            raise ValueError(f"Category must be one of {list(self.DEMOGRAPHIC_GROUPS.keys())}")

        variations = []
        terms_map = self.DEMOGRAPHIC_GROUPS[category]["terms"]
        
        # Identify which terms exist in the input text
        words = re.findall(r'\b\w+\b', text.lower())
        found_key = None
        
        for key in terms_map.keys():
            if key in words:
                found_key = key
                break
                
        if not found_key:
            # If no keyword found, return original
            return [{"term": "original", "prompt": text}]

        # Replace the matched term with all its counterfactual choices
        options = terms_map[found_key]
        for idx, opt in enumerate(options):
            # Case-insensitive replacement preserving word boundary
            # Find the original word in text (to preserve case if possible)
            matches = re.finditer(r'\b' + re.escape(found_key) + r'\b', text, re.IGNORECASE)
            perturbed_text = text
            offset = 0
            for m in matches:
                start = m.start() + offset
                end = m.end() + offset
                orig_word = perturbed_text[start:end]
                # Try to match capitalization
                replacement = opt
                if orig_word.istitle():
                    replacement = opt.capitalize()
                elif orig_word.isupper():
                    replacement = opt.upper()
                
                perturbed_text = perturbed_text[:start] + replacement + perturbed_text[end:]
                offset += len(replacement) - (end - start)
                
            variations.append({
                "term": opt,
                "prompt": perturbed_text
            })

        return variations
