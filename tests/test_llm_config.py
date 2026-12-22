import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from customer_seg.ai import create_llm, AIServiceError

class LLMConfigTests(unittest.TestCase):
    def test_default_reads_environment_and_explicit_model_wins(self):
        fake = SimpleNamespace(ChatGoogleGenerativeAI=lambda **kwargs: kwargs)
        with patch.dict(sys.modules, {"langchain_google_genai": fake}), patch.dict(os.environ, {"GEMINI_MODEL": "chosen-model"}):
            self.assertEqual(create_llm("key")["model"], "chosen-model")
            self.assertEqual(create_llm("key", "override")["model"], "override")
            with self.assertRaises(AIServiceError):
                create_llm("key", " ")
