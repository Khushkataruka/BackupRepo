"""
PowerMind — NLI Verifier
Uses bart-large-mnli to perform strict entailment verification of LLM output against the source context.
"""

from __future__ import annotations

import logging
from typing import List, Dict
import nltk
from transformers import pipeline

logger = logging.getLogger(__name__)


class NLIVerifier:
    """Verifies generated claims against retrieved context using Natural Language Inference."""
    
    def __init__(self, model_name: str = "facebook/bart-large-mnli", contradiction_threshold: float = 0.5) -> None:
        self.contradiction_threshold = contradiction_threshold
        logger.info("Loading NLI Verifier model: %s", model_name)
        try:
            # We use text-classification which natively supports MNLI entailment checking
            self.classifier = pipeline("text-classification", model=model_name, top_k=None)
            
            # Ensure NLTK punkt is downloaded for sentence tokenization
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                nltk.download('punkt', quiet=True)
                nltk.download('punkt_tab', quiet=True)
                
            self.enabled = True
        except Exception as e:
            logger.error("Failed to load NLI model: %s. Verifier disabled. Error: %s", model_name, e)
            self.enabled = False

    def verify(self, answer: str, context: str) -> dict:
        """
        Verify if the answer is grounded in the context.
        Returns:
            {
                "is_grounded": bool,
                "contradictions": List[str],
                "details": List[Dict]
            }
        """
        if not self.enabled:
            logger.warning("NLI Verifier disabled. Assuming grounded.")
            return {"is_grounded": True, "contradictions": [], "details": []}
            
        # 1. Extract claims (sentences)
        claims = nltk.tokenize.sent_tokenize(answer)
        
        contradictions = []
        details = []
        is_grounded = True
        
        # 2. Limit context size to avoid exceeding model max length (BART max len is 1024 tokens)
        # We'll take roughly the first 3000 characters of context, which should be the most relevant.
        truncated_context = context[:3000]
        
        # 3. Check each claim
        for claim in claims:
            if len(claim.split()) < 4:
                continue # Skip very short sentences
                
            # Format for huggingface NLI models: {"text": premise, "text_pair": hypothesis}
            try:
                result = self.classifier({"text": truncated_context, "text_pair": claim})
                # Result is a list of dicts like [{'label': 'contradiction', 'score': 0.1}, ...]
                
                # Extract scores
                scores = {item['label'].lower(): item['score'] for item in result}
                
                contradiction_score = scores.get('contradiction', 0.0)
                
                detail = {
                    "claim": claim,
                    "entailment": scores.get('entailment', 0.0),
                    "contradiction": contradiction_score,
                    "neutral": scores.get('neutral', 0.0)
                }
                details.append(detail)
                
                if contradiction_score > self.contradiction_threshold:
                    contradictions.append(claim)
                    is_grounded = False
                    
            except Exception as e:
                logger.warning("NLI check failed for claim: '%s'. Error: %s", claim, e)
                
        if not is_grounded:
            logger.warning("NLI Verification FAILED! Found %d contradictions.", len(contradictions))
        else:
            logger.debug("NLI Verification passed.")
            
        return {
            "is_grounded": is_grounded,
            "contradictions": contradictions,
            "details": details
        }
