import unittest
from config import config
from rag_chatbot import RAGChatbot

class TestBasic(unittest.TestCase):
    def test_config_export(self):
        data = config.export()
        self.assertIn('PRIMARY_RAG_MODEL', data)
        self.assertIn('LAZY_MODEL_LOADING', data)

    def test_lazy_loading(self):
        bot = RAGChatbot()
        # Model should not be loaded until chat invoked (if lazy enabled)
        if config.LAZY_MODEL_LOADING:
            self.assertIsNone(bot.prompter)
            resp = bot.chat("Test question", use_rag=False)
            # Direct chat should load model (real or dummy)
            self.assertIsNotNone(bot.prompter, "Model (or dummy) should be initialized after first chat call")
            self.assertIn('response', resp)
            # Ensure dummy fallback still produces recognizable response
            self.assertTrue(len(resp.get('response','')) > 0)
        else:
            self.assertIsNotNone(bot.prompter)

    def test_embedding_fallback(self):
        bot = RAGChatbot()
        # Force semantic search (should not raise even if embeddings absent)
        results = bot.embedding_manager.semantic_search("health check", result_count=1)
        self.assertIsInstance(results, list)

if __name__ == '__main__':
    unittest.main()