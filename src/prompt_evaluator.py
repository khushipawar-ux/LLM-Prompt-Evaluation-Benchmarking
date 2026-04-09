import re
from dataclasses import dataclass
from typing import Dict, List, Any
from rapidfuzz import fuzz

@dataclass
class EvaluationResult:
    model: str
    template: str
    prompt_id: str
    question: str
    response: str
    expected_answer: str
    accuracy: float
    relevance: float
    hallucination: float

class PromptEvaluator:
    def __init__(self, client_map: Dict[str, Any]):
        self.client_map = client_map

    def evaluate_suite(self, tests: List[Dict[str, Any]], templates: Dict[str, str], selected_models: List[str], selected_templates: List[str]) -> List[Dict[str, Any]]:
        results = []

        for model_tag in selected_models:
            provider, model_name = model_tag.split(":", 1)
            client = self.client_map.get(provider)
            if not client:
                continue

            for template_key in selected_templates:
                template_text = templates.get(template_key)
                if template_text is None:
                    continue

                for test in tests:
                    prompt_text = self.fill_template(template_text, test)
                    response = client.generate(model=model_name, prompt=prompt_text)
                    scores = self.score_response(response, test["answer"])
                    results.append(
                        EvaluationResult(
                            model=model_tag,
                            template=template_key,
                            prompt_id=test["id"],
                            question=test["question"],
                            response=response,
                            expected_answer=test["answer"],
                            accuracy=scores["accuracy"],
                            relevance=scores["relevance"],
                            hallucination=scores["hallucination"],
                        ).__dict__
                    )
        return results

    @staticmethod
    def fill_template(template: str, test: Dict[str, Any]) -> str:
        return template.format(question=test["question"], answer=test.get("answer", ""))

    @staticmethod
    def score_response(response: str, expected: str) -> Dict[str, float]:
        accuracy = PromptEvaluator.score_accuracy(response, expected)
        relevance = PromptEvaluator.score_relevance(response, expected)
        hallucination = PromptEvaluator.score_hallucination(response, expected)
        return {
            "accuracy": round(accuracy, 3),
            "relevance": round(relevance, 3),
            "hallucination": round(hallucination, 3),
        }

    @staticmethod
    def score_accuracy(response: str, expected: str) -> float:
        if not expected or not response:
            return 0.0
        ratio = fuzz.token_set_ratio(response, expected) / 100.0
        return min(max(ratio, 0.0), 1.0)

    @staticmethod
    def score_relevance(response: str, expected: str) -> float:
        if not response:
            return 0.0
        expected_tokens = set(re.findall(r"\w+", expected.lower()))
        response_tokens = set(re.findall(r"\w+", response.lower()))
        if not expected_tokens:
            return 1.0
        overlap = len(expected_tokens.intersection(response_tokens))
        return min(overlap / len(expected_tokens), 1.0)

    @staticmethod
    def score_hallucination(response: str, expected: str) -> float:
        if not response:
            return 0.0
        if not expected:
            return 0.5

        numeric_mismatch = 0.0
        expected_numbers = re.findall(r"\d+", expected)
        response_numbers = re.findall(r"\d+", response)
        if expected_numbers and response_numbers and expected_numbers[0] != response_numbers[0]:
            numeric_mismatch = 0.5

        unsupported_facts = 0
        if "as an AI" in response.lower() or "i don'" in response.lower():
            unsupported_facts = 0.3

        similarity = fuzz.token_set_ratio(response, expected) / 100.0
        hallucination_score = min(max(1.0 - similarity + numeric_mismatch + unsupported_facts, 0.0), 1.0)
        return hallucination_score
