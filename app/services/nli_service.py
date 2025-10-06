"""Natural Language Inference service for memory search relevance evaluation."""

import asyncio
import time
from functools import lru_cache
from typing import List, Dict, Tuple, Optional, NamedTuple
from concurrent.futures import ThreadPoolExecutor

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)

# Global thread pool for NLI inference
_thread_pool: Optional[ThreadPoolExecutor] = None


def get_thread_pool() -> ThreadPoolExecutor:
    """Get or create the global thread pool for NLI inference."""
    global _thread_pool
    if _thread_pool is None:
        max_workers = getattr(settings, "memory_nli_threads", 2)
        _thread_pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="nli")
    return _thread_pool


class NLIResult(NamedTuple):
    """Result of NLI evaluation with score and relevance decision."""
    is_relevant: bool
    score: float


class NLIService:
    """Service for evaluating memory search relevance using Natural Language Inference."""
    
    def __init__(self):
        self._model = None
        self._tokenizer = None
        self._model_loaded = False
        self._load_lock = asyncio.Lock()
        self._entail_idx: Optional[int] = None
    
    def _resolve_entailment_index(self) -> int:
        """Resolve the entailment label index dynamically."""
        # Try config mapping
        cfg = getattr(self._model, "config", None)
        if cfg and hasattr(cfg, "id2label") and isinstance(cfg.id2label, dict):
            for i, lbl in cfg.id2label.items():
                if str(lbl).lower().startswith("entail"):
                    return int(i)
        # Fallback heuristic: last index (common: [contradiction, neutral, entailment])
        logger.warning("NLI id2label not found; assuming last index is entailment")
        return int(getattr(self._model, "num_labels", 3) - 1)
        
    async def _load_model(self):
        """Load the NLI model lazily."""
        if self._model_loaded or not settings.memory_nli_enabled:
            return
            
        async with self._load_lock:
            if self._model_loaded or not settings.memory_nli_enabled:  # Double-check after acquiring lock
                return
                
            try:
                # Load model in thread pool to avoid blocking
                await asyncio.to_thread(self._load_model_sync)
                self._entail_idx = self._resolve_entailment_index()
                self._model_loaded = True
                logger.info(f"NLI model loaded: {settings.memory_nli_model} (entail_idx={self._entail_idx})")
            except Exception as e:
                logger.error(f"Failed to load NLI model: {e}")
                raise
    
    def _load_model_sync(self):
        """Synchronous model loading (runs in thread pool)."""
        try:
            # Determine device and providers
            device = settings.memory_nli_device
            if device == "auto":
                try:
                    import torch
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                except ImportError:
                    device = "cpu"
            
            # Try ONNX runtime first if enabled
            if settings.memory_nli_use_onnx:
                try:
                    from optimum.onnxruntime import ORTModelForSequenceClassification
                    from transformers import AutoTokenizer
                    
                    # Select execution provider based on device
                    if device == "cuda":
                        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    else:
                        providers = ["CPUExecutionProvider"]
                    
                    self._model = ORTModelForSequenceClassification.from_pretrained(
                        settings.memory_nli_model,
                        provider=providers[0],  # Primary provider
                        use_cache=True,  # Cache ONNX export
                    )
                    self._tokenizer = AutoTokenizer.from_pretrained(settings.memory_nli_model)
                    logger.info(f"Using ONNX runtime for NLI inference (provider: {providers[0]})")
                    return
                    
                except (ImportError, Exception) as e:
                    logger.warning(f"ONNX loading failed, falling back to PyTorch: {e}")
            
            # Fall back to PyTorch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            import torch
            
            self._tokenizer = AutoTokenizer.from_pretrained(settings.memory_nli_model)
            self._model = AutoModelForSequenceClassification.from_pretrained(settings.memory_nli_model)
            
            # Move model to device
            if device == "cuda" and torch.cuda.is_available():
                self._model = self._model.cuda()
                logger.info("Using PyTorch for NLI inference (device: cuda)")
            else:
                logger.info("Using PyTorch for NLI inference (device: cpu)")
                
        except Exception as e:
            logger.error(f"Error loading NLI model: {e}")
            raise
    
    @lru_cache(maxsize=1000)
    def _cached_inference(self, query: str, candidate: str, cache_key: str) -> float:
        """Cached inference with TTL simulation via cache_key."""
        return self._run_inference_sync(query, candidate)
    
    def clear_cache(self):
        """Clear the inference cache."""
        try:
            self._cached_inference.cache_clear()  # type: ignore[attr-defined]
        except Exception:
            pass
    
    def _run_inference_sync(self, query: str, candidate: str) -> float:
        """Run NLI inference synchronously (called in thread pool)."""
        try:
            import torch
            
            # Format as entailment task: premise -> hypothesis
            premise = f"The user is asking: {query}"
            hypothesis = f"The answer is: {candidate}"
            
            # Tokenize
            inputs = self._tokenizer(
                premise, 
                hypothesis, 
                return_tensors="pt", 
                truncation=True, 
                padding=True,
                max_length=512
            )
            
            # Run inference with proper torch context
            with torch.inference_mode():
                outputs = self._model(**inputs)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
                idx = self._entail_idx if self._entail_idx is not None else probs.shape[-1] - 1
                entailment_prob = float(probs[idx])
                
            return entailment_prob
            
        except Exception as e:
            logger.error(f"NLI inference error: {e}")
            return 0.0
    
    async def is_relevant(self, query: str, candidate: str) -> bool:
        """Check if a candidate memory entry is relevant to the query."""
        if not settings.memory_nli_enabled:
            return True
            
        try:
            # Load model if needed
            await self._load_model()
            
            # Create cache key with timestamp for TTL simulation (15 min buckets)
            cache_timestamp = int(time.time() // 900)  # 15 min buckets
            cache_key = f"{cache_timestamp}"
            
            # Run inference in thread pool
            entailment_prob = await asyncio.to_thread(
                self._cached_inference,
                query,
                candidate,
                cache_key
            )
            
            is_relevant = entailment_prob >= settings.memory_nli_threshold
            
            logger.debug(
                f"NLI evaluation: query='{query[:50]}...', candidate='{candidate[:50]}...', "
                f"prob={entailment_prob:.3f}, relevant={is_relevant}"
            )
            
            return is_relevant
            
        except Exception as e:
            logger.error(f"NLI evaluation failed: {e}")
            # On error, don't filter out the candidate
            return True
    
    async def is_relevant_with_score(self, query: str, candidate: str) -> NLIResult:
        """Check relevance and return both decision and score."""
        if not settings.memory_nli_enabled:
            return NLIResult(is_relevant=True, score=1.0)
            
        try:
            # Load model if needed
            await self._load_model()
            
            # Create cache key with timestamp for TTL simulation (15 min buckets)
            cache_timestamp = int(time.time() // 900)  # 15 min buckets
            cache_key = f"{cache_timestamp}"
            
            # Run inference in thread pool
            entailment_prob = await asyncio.to_thread(
                self._cached_inference,
                query,
                candidate,
                cache_key
            )
            
            is_relevant = entailment_prob >= settings.memory_nli_threshold
            
            logger.debug(
                f"NLI evaluation: query='{query[:50]}...', candidate='{candidate[:50]}...', "
                f"prob={entailment_prob:.3f}, relevant={is_relevant}"
            )
            
            return NLIResult(is_relevant=is_relevant, score=entailment_prob)
            
        except Exception as e:
            logger.error(f"NLI evaluation failed: {e}")
            # On error, don't filter out the candidate
            return NLIResult(is_relevant=True, score=0.0)
    
    async def batch_is_relevant(self, query: str, candidates: List[str]) -> List[bool]:
        """Batch evaluation of multiple candidates for efficiency."""
        if not settings.memory_nli_enabled:
            return [True] * len(candidates)
            
        if not candidates:
            return []
            
        try:
            # Load model if needed
            await self._load_model()
            
            # Run batch inference in thread pool
            results = await asyncio.to_thread(
                self._batch_inference_sync,
                query,
                candidates
            )
            
            return results
            
        except Exception as e:
            logger.error(f"Batch NLI evaluation failed: {e}")
            # On error, don't filter out any candidates
            return [True] * len(candidates)
    
    async def batch_is_relevant_with_scores(self, query: str, candidates: List[str]) -> List[NLIResult]:
        """Batch evaluation with scores for telemetry."""
        if not settings.memory_nli_enabled:
            return [NLIResult(is_relevant=True, score=1.0)] * len(candidates)
            
        if not candidates:
            return []
            
        try:
            # Load model if needed
            await self._load_model()
            
            # Run batch inference in thread pool
            results = await asyncio.to_thread(
                self._batch_inference_with_scores_sync,
                query,
                candidates
            )
            
            return results
            
        except Exception as e:
            logger.error(f"Batch NLI evaluation failed: {e}")
            # On error, don't filter out any candidates
            return [NLIResult(is_relevant=True, score=0.0)] * len(candidates)
    
    def _batch_inference_sync(self, query: str, candidates: List[str]) -> List[bool]:
        """Run batch NLI inference synchronously."""
        try:
            import torch
            
            # Prepare batch inputs
            premises = [f"The user is asking: {query}"] * len(candidates)
            hypotheses = [f"The answer is: {candidate}" for candidate in candidates]
            
            # Tokenize batch
            inputs = self._tokenizer(
                premises,
                hypotheses,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512
            )
            
            # Run batch inference
            with torch.inference_mode():
                outputs = self._model(**inputs)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
                idx = self._entail_idx if self._entail_idx is not None else probs.shape[-1] - 1
                entail = probs[:, idx].tolist()
            
            thr = float(settings.memory_nli_threshold)
            results = [p >= thr for p in entail]
            
            # Log batch results
            for c, p, r in zip(candidates, entail, results):
                logger.debug(f"NLI: '{c[:48]}…' prob={p:.3f} keep={r}")
            
            return results
            
        except Exception as e:
            logger.error(f"Batch NLI inference error: {e}")
            return [True] * len(candidates)
    
    def _batch_inference_with_scores_sync(self, query: str, candidates: List[str]) -> List[NLIResult]:
        """Run batch NLI inference with scores synchronously."""
        try:
            import torch
            
            # Prepare batch inputs
            premises = [f"The user is asking: {query}"] * len(candidates)
            hypotheses = [f"The answer is: {candidate}" for candidate in candidates]
            
            # Tokenize batch
            inputs = self._tokenizer(
                premises,
                hypotheses,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512
            )
            
            # Run batch inference
            with torch.inference_mode():
                outputs = self._model(**inputs)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
                idx = self._entail_idx if self._entail_idx is not None else probs.shape[-1] - 1
                entail = probs[:, idx].tolist()
            
            thr = float(settings.memory_nli_threshold)
            results = [NLIResult(is_relevant=p >= thr, score=p) for p in entail]
            
            # Log batch results
            for c, result in zip(candidates, results):
                logger.debug(f"NLI: '{c[:48]}…' prob={result.score:.3f} keep={result.is_relevant}")
            
            return results
            
        except Exception as e:
            logger.error(f"Batch NLI inference error: {e}")
            return [NLIResult(is_relevant=True, score=0.0)] * len(candidates)


# Global service instance
nli_service = NLIService()
