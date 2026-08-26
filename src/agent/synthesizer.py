"""LLM-powered research gap synthesis and hypothesis generation engine."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, TypeVar

try:
    import litellm
    from litellm.exceptions import ContextWindowExceededError, RateLimitError, APIError
except ImportError as err:
    raise ImportError(
        "litellm is not installed. Please install it with 'pip install litellm'."
    ) from err

from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)
from pydantic import ValidationError

from src.models import (
    ResearchGap,
    PICOHypothesis,
    StructuralHole,
    TopicTrend,
    ScientometricScore,
    Paper,
    GapType,
)
from src.config import settings
from src.agent.prompts import (
    SYSTEM_PROMPT,
    GAP_ANALYSIS_PROMPT,
    PICO_HYPOTHESIS_PROMPT,
    FEASIBILITY_SCORING_PROMPT,
    format_structural_holes,
    format_topic_trends,
    format_papers_context,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")


class SynthesisError(Exception):
    """Raised when LLM synthesis operations fail."""


class Synthesizer:
    """LLM-powered research gap synthesis and hypothesis generation engine.
    
    Uses LiteLLM to support multiple providers: Ollama (local), OpenAI,
    Anthropic (Claude), Google (Gemini), OpenRouter, and 100+ others.
    """
    
    def __init__(self, model: str = "", api_base: str = "", api_key: str = ""):
        """Initialize the synthesizer.
        
        Args:
            model: The LLM model to use. Defaults to settings.llm_model.
            api_base: The API base URL. Defaults to settings.llm_api_base.
            api_key: The API key. Defaults to settings.llm_api_key.
        """
        self._model = model or settings.llm_model
        self._api_base = api_base or settings.llm_api_base
        self._api_key = api_key or settings.llm_api_key
        self._temperature = settings.llm_temperature

    def analyze_gaps(
        self,
        structural_holes: list[StructuralHole],
        topic_trends: list[TopicTrend],
        scientometric_scores: list[ScientometricScore],
        bridge_papers: list[Paper],
        corpus_stats: dict[str, Any],
    ) -> list[ResearchGap]:
        """Analyze research data to identify research gaps.
        
        Args:
            structural_holes: Identified structural holes.
            topic_trends: Identified topic trends.
            scientometric_scores: Scientometric scores for context.
            bridge_papers: Relevant papers for bridging holes.
            corpus_stats: Statistics about the corpus.
            
        Returns:
            A list of identified research gaps.
            
        Raises:
            SynthesisError: If gap synthesis fails.
        """
        if not structural_holes and not topic_trends:
            return []
            
        try:
            holes_context = format_structural_holes(structural_holes)
            trends_context = format_topic_trends(topic_trends)
            papers_context = format_papers_context(bridge_papers)
            
            prompt = GAP_ANALYSIS_PROMPT.format(
                structural_holes=holes_context,
                topic_trends=trends_context,
                papers_context=papers_context,
                corpus_stats=json.dumps(corpus_stats, indent=2),
            )
            
            response_text = self._call_llm(prompt, "list of research gaps")
            gaps = self._parse_json_response(response_text, ResearchGap)
            
            # Validate required fields are present
            valid_gaps = []
            for gap in gaps:
                if gap.gap_type is not None and gap.description:
                    valid_gaps.append(gap)
                else:
                    logger.warning("Skipping invalid gap missing required fields: %s", gap)
                    
            return valid_gaps
            
        except Exception as e:
            logger.error("Failed to analyze gaps: %s", e)
            raise SynthesisError(f"Gap analysis failed: {e}") from e

    def generate_hypotheses(
        self,
        gaps: list[ResearchGap],
        evidence_papers: list[Paper]
    ) -> list[PICOHypothesis]:
        """Generate testable PICO hypotheses for identified research gaps.
        
        Args:
            gaps: Identified research gaps.
            evidence_papers: Papers serving as evidence.
            
        Returns:
            A list of generated PICO hypotheses.
            
        Raises:
            SynthesisError: If hypothesis generation fails.
        """
        if not gaps:
            return []
            
        all_hypotheses = []
        for gap in gaps:
            try:
                # Find relevant papers
                relevant_papers = [
                    p for p in evidence_papers
                    if p.pmid and p.pmid in gap.supporting_pmids
                ]
                
                evidence_context = format_papers_context(relevant_papers)
                prompt = PICO_HYPOTHESIS_PROMPT.format(
                    gap_description=gap.description,
                    evidence=evidence_context,
                )
                
                response_text = self._call_llm(prompt, "list of PICO hypotheses")
                hypotheses = self._parse_json_response(response_text, PICOHypothesis)
                all_hypotheses.extend(hypotheses)
                
            except Exception as e:
                logger.error("Failed to generate hypotheses for gap %s: %s", gap.id, e)
                # Continue generating hypotheses for other gaps rather than failing entirely
                
        return all_hypotheses

    def score_feasibility(
        self,
        gaps: list[ResearchGap],
        evidence_papers: list[Paper]
    ) -> list[ResearchGap]:
        """Score research gaps for novelty and feasibility.
        
        Args:
            gaps: Identified research gaps to score.
            evidence_papers: Papers serving as evidence.
            
        Returns:
            A list of research gaps with updated scores.
            
        Raises:
            SynthesisError: If feasibility scoring fails.
        """
        for gap in gaps:
            try:
                relevant_papers = [
                    p for p in evidence_papers
                    if p.pmid and p.pmid in gap.supporting_pmids
                ]
                
                evidence_context = format_papers_context(relevant_papers)
                prompt = FEASIBILITY_SCORING_PROMPT.format(
                    gap_description=gap.description,
                    evidence=evidence_context,
                )
                
                response_text = self._call_llm(prompt, "feasibility scores")
                
                # We expect a simple JSON dictionary with novelty_score and feasibility_score
                scores_list = self._parse_json_response(response_text, dict)
                if scores_list:
                    scores = scores_list[0]
                    gap.novelty_score = scores.get("novelty_score", gap.novelty_score)
                    gap.feasibility_score = scores.get("feasibility_score", gap.feasibility_score)
                
            except Exception as e:
                logger.error("Failed to score feasibility for gap %s: %s", gap.id, e)
                # Keep original scores on failure
                
        return gaps

    @retry(
        retry=retry_if_exception_type((RateLimitError, APIError, ContextWindowExceededError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    def _call_llm(self, user_prompt: str, response_description: str = "") -> str:
        """Call the underlying LLM via litellm.
        
        Args:
            user_prompt: The prompt to send to the LLM.
            response_description: Description of expected response for logging.
            
        Returns:
            The text response from the LLM.
            
        Raises:
            SynthesisError: If the LLM call fails completely.
        """
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]
        
        kwargs = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "timeout": 120,
        }
        
        if self._api_base and self._model.startswith("ollama/"):
            kwargs["api_base"] = self._api_base
            
        if self._api_key:
            kwargs["api_key"] = self._api_key
            
        try:
            logger.debug("Calling LLM %s. Prompt length: %d", self._model, len(user_prompt))
            response = litellm.completion(**kwargs)
            
            content = response.choices[0].message.content
            if not content:
                raise SynthesisError("Received empty response from LLM.")
                
            logger.info(
                "LLM call successful. Model: %s, Prompt len: %d, Response len: %d",
                self._model, len(user_prompt), len(content)
            )
            return content
            
        except Exception as e:
            prompt_preview = user_prompt[:500] + "..." if len(user_prompt) > 500 else user_prompt
            logger.error("LLM call failed: %s. Prompt preview: %s", e, prompt_preview)
            raise SynthesisError(f"LLM call failed: {e}") from e

    def _parse_json_response(self, response_text: str, model_class: type[T]) -> list[T]:
        """Parse a JSON response string into model instances.
        
        Args:
            response_text: The raw text response from the LLM.
            model_class: The Pydantic model (or dict) to parse into.
            
        Returns:
            A list of validated instances of model_class.
            
        Raises:
            SynthesisError: If the JSON cannot be parsed or validated.
        """
        # Try to extract JSON from markdown code blocks
        json_pattern = re.compile(r"```json\s*(.*?)\s*```", re.DOTALL)
        match = json_pattern.search(response_text)
        
        text_to_parse = match.group(1) if match else response_text
        
        try:
            data = json.loads(text_to_parse)
        except json.JSONDecodeError:
            # Fallback regex to find array or object
            array_match = re.search(r"\[.*\]", response_text, re.DOTALL)
            object_match = re.search(r"\{.*\}", response_text, re.DOTALL)
            
            try:
                if array_match:
                    data = json.loads(array_match.group(0))
                elif object_match:
                    data = json.loads(object_match.group(0))
                else:
                    raise ValueError("No JSON structure found in response.")
            except (json.JSONDecodeError, ValueError) as err:
                logger.error("Failed to parse JSON response: %s\nRaw response: %s", err, response_text)
                raise SynthesisError("Failed to parse JSON response") from err

        if isinstance(data, dict):
            data = [data]
            
        if not isinstance(data, list):
            raise SynthesisError(f"Expected a list or dict, got {type(data)}")
            
        results = []
        for item in data:
            if model_class is dict:
                results.append(item)
            else:
                try:
                    instance = model_class(**item)
                    results.append(instance)
                except ValidationError as e:
                    logger.warning("Failed to validate item against %s: %s\nItem: %s", model_class.__name__, e, item)
                    
        return results
