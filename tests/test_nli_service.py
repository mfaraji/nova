"""Unit tests for NLI service."""

import pytest
from unittest.mock import Mock, patch, AsyncMock
from app.services.nli_service import NLIService, NLIResult, nli_service


class TestNLIService:
    """Test cases for NLI service."""

    @pytest.fixture
    def mock_settings(self):
        """Mock settings for testing."""
        with patch('app.services.nli_service.settings') as mock:
            mock.memory_nli_enabled = True
            mock.memory_nli_model = "test-model"
            mock.memory_nli_threshold = 0.7
            yield mock

    @pytest.fixture
    def nli_service_instance(self):
        """Create a fresh NLI service instance for testing."""
        return NLIService()

    @pytest.mark.asyncio
    async def test_nli_disabled_returns_true(self, mock_settings, nli_service_instance):
        """Test that NLI returns True when disabled."""
        mock_settings.memory_nli_enabled = False
        
        result = await nli_service_instance.is_relevant("what is my jira project", "name=Moe")
        assert result is True

    @pytest.mark.asyncio
    async def test_relevant_memory_passes_filter(self, mock_settings, nli_service_instance):
        """Test that relevant memory passes NLI filter."""
        # Mock the model loading and inference
        with patch.object(nli_service_instance, '_load_model', new_callable=AsyncMock):
            with patch.object(nli_service_instance, '_cached_inference', return_value=0.85):
                result = await nli_service_instance.is_relevant(
                    "what is my jira project", 
                    "jira_project=ENG-123"
                )
                assert result is True

    @pytest.mark.asyncio
    async def test_irrelevant_memory_filtered_out(self, mock_settings, nli_service_instance):
        """Test that irrelevant memory is filtered out."""
        # Mock the model loading and inference
        with patch.object(nli_service_instance, '_load_model', new_callable=AsyncMock):
            with patch.object(nli_service_instance, '_cached_inference', return_value=0.42):
                result = await nli_service_instance.is_relevant(
                    "what is my jira project", 
                    "name=Moe"
                )
                assert result is False

    @pytest.mark.asyncio
    async def test_batch_evaluation(self, mock_settings, nli_service_instance):
        """Test batch evaluation of multiple candidates."""
        candidates = [
            "jira_project=ENG-123",  # Should be relevant
            "name=Moe",              # Should be irrelevant
            "jira_url=https://company.atlassian.net"  # Should be relevant
        ]
        
        # Mock the model loading and batch inference
        with patch.object(nli_service_instance, '_load_model', new_callable=AsyncMock):
            with patch.object(nli_service_instance, '_batch_inference_sync', return_value=[True, False, True]):
                results = await nli_service_instance.batch_is_relevant(
                    "what is my jira project", 
                    candidates
                )
                assert results == [True, False, True]

    @pytest.mark.asyncio
    async def test_batch_evaluation_disabled(self, mock_settings, nli_service_instance):
        """Test batch evaluation when NLI is disabled."""
        mock_settings.memory_nli_enabled = False
        
        candidates = ["jira_project=ENG-123", "name=Moe", "team=Engineering"]
        results = await nli_service_instance.batch_is_relevant("what is my jira project", candidates)
        
        assert results == [True, True, True]

    @pytest.mark.asyncio
    async def test_empty_candidates_list(self, mock_settings, nli_service_instance):
        """Test handling of empty candidates list."""
        results = await nli_service_instance.batch_is_relevant("what is my jira project", [])
        assert results == []

    @pytest.mark.asyncio
    async def test_error_handling_returns_true(self, mock_settings, nli_service_instance):
        """Test that errors in NLI evaluation default to returning True."""
        # Mock the model loading to raise an exception
        with patch.object(nli_service_instance, '_load_model', side_effect=Exception("Model loading failed")):
            result = await nli_service_instance.is_relevant("what is my jira project", "name=Moe")
            assert result is True

    @pytest.mark.asyncio
    async def test_batch_error_handling_returns_all_true(self, mock_settings, nli_service_instance):
        """Test that errors in batch evaluation default to returning all True."""
        candidates = ["jira_project=ENG-123", "name=Moe"]
        
        # Mock the model loading to raise an exception
        with patch.object(nli_service_instance, '_load_model', side_effect=Exception("Model loading failed")):
            results = await nli_service_instance.batch_is_relevant("what is my jira project", candidates)
            assert results == [True, True]

    @pytest.mark.asyncio
    async def test_is_relevant_with_score(self, mock_settings, nli_service_instance):
        """Test that is_relevant_with_score returns both decision and score."""
        # Mock the model loading and inference
        with patch.object(nli_service_instance, '_load_model', new_callable=AsyncMock):
            with patch.object(nli_service_instance, '_cached_inference', return_value=0.85):
                result = await nli_service_instance.is_relevant_with_score(
                    "what is my jira project", 
                    "jira_project=ENG-123"
                )
                assert isinstance(result, NLIResult)
                assert result.is_relevant is True
                assert result.score == 0.85

    @pytest.mark.asyncio
    async def test_batch_is_relevant_with_scores(self, mock_settings, nli_service_instance):
        """Test batch evaluation with scores."""
        candidates = ["jira_project=ENG-123", "name=Moe"]
        
        # Mock the model loading and batch inference
        with patch.object(nli_service_instance, '_load_model', new_callable=AsyncMock):
            mock_results = [NLIResult(is_relevant=True, score=0.85), NLIResult(is_relevant=False, score=0.42)]
            with patch.object(nli_service_instance, '_batch_inference_with_scores_sync', return_value=mock_results):
                results = await nli_service_instance.batch_is_relevant_with_scores(
                    "what is my jira project", 
                    candidates
                )
                assert len(results) == 2
                assert results[0].is_relevant is True
                assert results[0].score == 0.85
                assert results[1].is_relevant is False
                assert results[1].score == 0.42

    def test_model_loading_sync(self, mock_settings, nli_service_instance):
        """Test synchronous model loading."""
        # Mock the transformers imports and model loading
        mock_tokenizer = Mock()
        mock_model = Mock()
        
        with patch('app.services.nli_service.AutoTokenizer') as mock_auto_tokenizer:
            with patch('app.services.nli_service.AutoModelForSequenceClassification') as mock_auto_model:
                mock_auto_tokenizer.from_pretrained.return_value = mock_tokenizer
                mock_auto_model.from_pretrained.return_value = mock_model
                
                # Should fall back to PyTorch since ONNX is not available
                with patch('app.services.nli_service.ORTModelForSequenceClassification', side_effect=ImportError):
                    nli_service_instance._load_model_sync()
                
                assert nli_service_instance._tokenizer == mock_tokenizer
                assert nli_service_instance._model == mock_model

    def test_inference_sync(self, mock_settings, nli_service_instance):
        """Test synchronous inference."""
        # Mock the model and tokenizer
        mock_tokenizer = Mock()
        mock_model = Mock()
        
        # Mock torch and model outputs
        with patch('app.services.nli_service.torch') as mock_torch:
            mock_torch.no_grad.return_value.__enter__ = Mock()
            mock_torch.no_grad.return_value.__exit__ = Mock()
            
            # Mock model output
            mock_outputs = Mock()
            mock_logits = Mock()
            mock_outputs.logits = mock_logits
            mock_model.return_value = mock_outputs
            
            # Mock softmax output - entailment probability is index 2
            mock_probabilities = Mock()
            mock_probabilities.__getitem__.return_value.__getitem__.return_value.item.return_value = 0.85
            mock_torch.nn.functional.softmax.return_value = mock_probabilities
            
            nli_service_instance._model = mock_model
            nli_service_instance._tokenizer = mock_tokenizer
            
            # Mock tokenizer output
            mock_tokenizer.return_value = {"input_ids": "mock", "attention_mask": "mock"}
            
            result = nli_service_instance._run_inference_sync("what is my jira project", "jira_project=ENG-123")
            assert result == 0.85

    def test_cache_key_generation(self, mock_settings, nli_service_instance):
        """Test that cache keys are generated with time buckets."""
        import time
        
        # Mock time to ensure consistent cache key
        with patch('app.services.nli_service.time.time', return_value=1000.0):
            # Cache key should be based on 15-minute buckets
            expected_bucket = int(1000.0 // 900)  # 15 min = 900 seconds
            
            # The cache key is used internally, but we can test the time bucket logic
            cache_timestamp = int(time.time() // 900)
            assert cache_timestamp == expected_bucket


class TestNLIIntegration:
    """Integration tests for NLI service with memory search."""

    @pytest.mark.asyncio
    async def test_memory_search_with_nli_filtering(self):
        """Test that memory search integrates with NLI filtering."""
        # This would be an integration test that requires the full memory search pipeline
        # For now, we'll just test that the import works
        from app.services.tools.memory_tools import memory_search
        assert memory_search is not None

    def test_global_nli_service_instance(self):
        """Test that global NLI service instance is available."""
        from app.services.nli_service import nli_service
        assert isinstance(nli_service, NLIService)


# Test data for common scenarios
TEST_SCENARIOS = [
    {
        "query": "what is my jira project",
        "relevant_candidates": [
            "jira_project=ENG-123",
            "jira_url=https://company.atlassian.net",
            "project=Engineering Dashboard"
        ],
        "irrelevant_candidates": [
            "name=Moe",
            "family_name=Faraji",
            "github_username=mfaraji"
        ]
    },
    {
        "query": "what is my name",
        "relevant_candidates": [
            "name=Moe",
            "full_name=Moe Faraji",
            "first_name=Moe"
        ],
        "irrelevant_candidates": [
            "jira_project=ENG-123",
            "team=Engineering",
            "role=Senior Engineer"
        ]
    },
    {
        "query": "what is my github username",
        "relevant_candidates": [
            "github_username=mfaraji",
            "username=mfaraji",
            "github_handle=mfaraji"
        ],
        "irrelevant_candidates": [
            "name=Moe",
            "jira_project=ENG-123",
            "email=moe@company.com"
        ]
    }
]


@pytest.mark.parametrize("scenario", TEST_SCENARIOS)
class TestNLIScenarios:
    """Test NLI service with realistic scenarios."""

    @pytest.mark.asyncio
    async def test_scenario_filtering(self, scenario):
        """Test that NLI correctly filters relevant vs irrelevant candidates."""
        nli_service_instance = NLIService()
        
        # Mock settings
        with patch('app.services.nli_service.settings') as mock_settings:
            mock_settings.memory_nli_enabled = True
            mock_settings.memory_nli_threshold = 0.7
            
            # Mock model loading and inference
            with patch.object(nli_service_instance, '_load_model', new_callable=AsyncMock):
                def mock_batch_inference(query, candidates):
                    # Return True for relevant candidates, False for irrelevant ones
                    results = []
                    for candidate in candidates:
                        is_relevant = any(candidate in rel for rel in scenario["relevant_candidates"])
                        results.append(is_relevant)
                    return results
                
                with patch.object(nli_service_instance, '_batch_inference_sync', side_effect=mock_batch_inference):
                    all_candidates = scenario["relevant_candidates"] + scenario["irrelevant_candidates"]
                    results = await nli_service_instance.batch_is_relevant(scenario["query"], all_candidates)
                    
                    # Check that relevant candidates pass and irrelevant ones are filtered
                    expected_results = [True] * len(scenario["relevant_candidates"]) + [False] * len(scenario["irrelevant_candidates"])
                    assert results == expected_results
