"""
tests/test_active_model.py — Unit tests for active model selection logic.

Tests OllamaClient.select_model() with various combinations of installed
models and preferred model settings.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import unittest
from unittest.mock import patch

from brain.ollama_client import OllamaClient


class TestSelectModel(unittest.TestCase):
    """Tests for OllamaClient.select_model()"""

    @patch("brain.ollama_client._http_get")
    def test_returns_none_when_no_models_installed(self, mock_get):
        """select_model() returns None when there are no installed models."""
        mock_get.return_value = {"models": []}
        client = OllamaClient()
        result = client.select_model()
        self.assertIsNone(result)

    @patch("brain.ollama_client._http_get")
    def test_returns_preferred_model_when_installed(self, mock_get):
        """select_model() returns the preferred model when it is installed."""
        mock_get.return_value = {
            "models": [
                {"name": "llama3.2:latest"},
                {"name": "mistral:latest"},
            ]
        }
        client = OllamaClient()
        result = client.select_model(preferred="llama3.2")
        self.assertEqual(result, "llama3.2:latest")

    @patch("brain.ollama_client._http_get")
    def test_preferred_model_full_name_with_tag(self, mock_get):
        """select_model() accepts 'llama3.2:latest' as a preferred model name."""
        mock_get.return_value = {
            "models": [{"name": "llama3.2:latest"}]
        }
        client = OllamaClient()
        result = client.select_model(preferred="llama3.2:latest")
        self.assertEqual(result, "llama3.2:latest")

    @patch("brain.ollama_client._http_get")
    def test_falls_back_to_preferred_list_when_no_preference(self, mock_get):
        """
        select_model() picks the best match from PREFERRED_MODELS
        when no preferred model is specified.
        """
        mock_get.return_value = {
            "models": [
                {"name": "gemma2:latest"},   # not high on the preferred list
                {"name": "mistral:latest"},  # higher priority
            ]
        }
        client = OllamaClient()
        # mistral is higher priority in PREFERRED_MODELS than gemma2
        result = client.select_model()
        self.assertEqual(result, "mistral:latest")

    @patch("brain.ollama_client._http_get")
    def test_falls_back_to_first_installed_when_no_preferred_match(self, mock_get):
        """
        select_model() falls back to the first installed model when none of the
        preferred models are installed.
        """
        mock_get.return_value = {
            "models": [{"name": "custom-model:latest"}]   # not in PREFERRED_MODELS
        }
        client = OllamaClient()
        result = client.select_model()
        self.assertEqual(result, "custom-model:latest")

    @patch("brain.ollama_client._http_get")
    def test_preferred_model_not_installed_falls_to_best_available(self, mock_get):
        """
        If the preferred model isn't installed, select_model() picks from
        PREFERRED_MODELS instead of returning None.
        """
        mock_get.return_value = {
            "models": [{"name": "phi3:latest"}]  # preferred="llama3.2" not installed
        }
        client = OllamaClient()
        result = client.select_model(preferred="llama3.2")
        # llama3.2 is not installed; phi3 is in PREFERRED_MODELS, so it should win
        self.assertEqual(result, "phi3:latest")

    @patch("brain.ollama_client._http_get")
    def test_offline_returns_none(self, mock_get):
        """select_model() returns None when Ollama is offline."""
        mock_get.return_value = None
        client = OllamaClient()
        result = client.select_model(preferred="llama3.2")
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
