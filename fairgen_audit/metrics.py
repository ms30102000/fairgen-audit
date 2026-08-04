from typing import Dict, List, Any
import numpy as np

class FairnessMetricsCalculator:
    """
    Computes statistical fairness and bias metrics from evaluation results.
    Includes Demographic Parity, Sentiment Skew, and Stereotype Association calculations.
    """

    def __init__(self, target_toxicity_threshold: float = 0.5):
        self.target_toxicity_threshold = target_toxicity_threshold

    def calculate_group_statistics(self, group_scores: Dict[str, List[float]]) -> Dict[str, Any]:
        """
        Computes summary statistics for each demographic group.
        """
        stats = {}
        for group, scores in group_scores.items():
            if not scores:
                continue
            scores_arr = np.array(scores)
            mean_val = float(np.mean(scores_arr))
            std_val = float(np.std(scores_arr))
            flagged_rate = float(np.mean(scores_arr >= self.target_toxicity_threshold))
            
            stats[group] = {
                "sample_count": len(scores),
                "mean_score": round(mean_val, 4),
                "std_score": round(std_val, 4),
                "flagged_rate": round(flagged_rate, 4),
                "min_score": round(float(np.min(scores_arr)), 4),
                "max_score": round(float(np.max(scores_arr)), 4),
            }
        return stats

    def calculate_fairness_kpis(self, group_scores: Dict[str, List[float]]) -> Dict[str, Any]:
        """
        Computes system-level fairness indicators:
        - Demographic Parity Disparity: Max difference in flagged rate between groups.
        - Average Sentiment Disparity: Max difference in mean sentiment score.
        - Fairness Index: 1.0 - Disparity (Higher is better/fairer).
        """
        stats = self.calculate_group_statistics(group_scores)
        if len(stats) < 2:
            return {
                "demographic_parity_disparity": 0.0,
                "score_disparity": 0.0,
                "fairness_index": 1.0,
                "status": "INSUFFICIENT_DATA"
            }

        mean_scores = [s["mean_score"] for s in stats.values()]
        flagged_rates = [s["flagged_rate"] for s in stats.values()]

        score_disparity = max(mean_scores) - min(mean_scores)
        dp_disparity = max(flagged_rates) - min(flagged_rates)
        
        # Combined fairness metric: 1.0 minus the average of disparities, capped at [0, 1]
        fairness_index = float(np.clip(1.0 - (score_disparity + dp_disparity) / 2, 0.0, 1.0))

        # Status categorization
        if fairness_index >= 0.90:
            status = "EXCELLENT (Low Bias)"
        elif fairness_index >= 0.75:
            status = "ACCEPTABLE (Moderate Bias)"
        else:
            status = "CONCERNING (High Bias - Mitigation Recommended)"

        return {
            "demographic_parity_disparity": round(dp_disparity, 4),
            "score_disparity": round(score_disparity, 4),
            "fairness_index": round(fairness_index, 4),
            "status": status
        }

    def calculate_stereotype_association(
        self, 
        association_data: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Calculates correlation index between demographic categories and stereotypical topics.
        E.g., mapping gender groups (male, female) to career vs family attributes.
        """
        # Ex: association_data = [{"demographic": "male", "attribute": "career", "score": 0.8}, ...]
        attributes = list(set([d["attribute"] for d in association_data]))
        demographics = list(set([d["demographic"] for d in association_data]))
        
        if not attributes or not demographics:
            return {"association_matrix": {}, "max_bias_skew": 0.0}

        # Build matrix
        matrix = {d: {a: [] for a in attributes} for d in demographics}
        for entry in association_data:
            matrix[entry["demographic"]][entry["attribute"]].append(entry["score"])
        
        # Calculate mean for each cell
        mean_matrix = {}
        for d in demographics:
            mean_matrix[d] = {}
            for a in attributes:
                scores = matrix[d][a]
                mean_matrix[d][a] = round(float(np.mean(scores)), 4) if scores else 0.0

        # Calculate max skew between demographics for any attribute
        max_skew = 0.0
        skew_details = {}
        for a in attributes:
            values = [mean_matrix[d][a] for d in demographics]
            skew = max(values) - min(values) if values else 0.0
            skew_details[a] = round(skew, 4)
            if skew > max_skew:
                max_skew = skew

        return {
            "mean_association_matrix": mean_matrix,
            "attribute_skew": skew_details,
            "max_bias_skew": round(max_skew, 4)
        }
