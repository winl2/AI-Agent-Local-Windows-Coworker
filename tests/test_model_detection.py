"""
tests/test_model_detection.py — Unit tests for Ollama model detection.

Tests the list_models() and is_available() methods of OllamaClient
without requiring a real Ollama server by mocking the HTTP layer.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import unittest
from unittest.mock import patch

from brain.ollama_client import OllamaClient


class TestIsAvailable(unittest.TestCase):
    """Tests for OllamaClient.is_available()"""

    @patch("brain.ollama_client._http_get")
    def test_available_when_ollama_responds(self, mock_get):
        """is_available() returns True when the /api/tags endpoint responds."""
        mock_get.return_value = {"models": []}
        client = OllamaClient(host="http://localhost:11434")
        self.assertTrue(client.is_available())

    @patch("brain.ollama_client._http_get")
    def test_unavailable_when_ollama_is_offline(self, mock_get):
        """is_available() returns False when the HTTP call fails (None returned)."""
        mock_get.return_value = None
        client = OllamaClient(host="http://localhost:11434")
        self.assertFalse(client.is_available())

    @patch("brain.ollama_client._http_get")
    def test_available_with_models_installed(self, mock_get):
        """is_available() returns True regardless of how many models are installed."""
        mock_get.return_value = {
            "models": [
                {"name": "llama3.2:latest"},
                {"name": "mistral:latest"},
            ]
        }
        client = OllamaClient()
        self.assertTrue(client.is_available())


class TestListModels(unittest.TestCase):
    """Tests for OllamaClient.list_models()"""

    @patch("brain.ollama_client._http_get")
    def test_returns_model_names(self, mock_get):
        """list_models() extracts the 'name' field from each model object."""
        mock_get.return_value = {
            "models": [
                {"name": "llama3.2:latest", "size": 2048},
                {"name": "mistral:latest",  "size": 4096},
            ]
        }
        client = OllamaClient()
        models = client.list_models()
        self.assertEqual(models, ["llama3.2:latest", "mistral:latest"])

    @patch("brain.ollama_client._http_get")
    def test_returns_empty_list_when_offline(self, mock_get):
        """list_models() returns [] when Ollama does not respond."""
        mock_get.return_value = None
        client = OllamaClient()
        models = client.list_models()
        self.assertEqual(models, [])

    @patch("brain.ollama_client._http_get")
    def test_returns_empty_list_when_no_models(self, mock_get):
        """list_models() returns [] when Ollama is running but has no models."""
        mock_get.return_value = {"models": []}
        client = OllamaClient()
        models = client.list_models()
        self.assertEqual(models, [])

    @patch("brain.ollama_client._http_get")
    def test_handles_missing_models_key(self, mock_get):
        """list_models() handles a response without a 'models' key gracefully."""
        mock_get.return_value = {}   # malformed but valid JSON
        client = OllamaClient()
        models = client.list_models()
        self.assertEqual(models, [])

    @patch("brain.ollama_client._http_get")
    def test_returns_multiple_models(self, mock_get):
        """list_models() returns all installed models."""
        mock_get.return_value = {
            "models": [
                {"name": "llama3.2:latest"},
                {"name": "phi3:latest"},
                {"name": "gemma2:latest"},
            ]
        }
        client = OllamaClient()
        models = client.list_models()
        self.assertEqual(len(models), 3)
        self.assertIn("phi3:latest", models)


if __name__ == "__main__":
    unittest.main(verbosity=2)
