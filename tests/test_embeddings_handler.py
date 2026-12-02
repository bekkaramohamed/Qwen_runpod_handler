import math
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HANDLER = Path(__file__).resolve().parents[1] / 'embeddings' / 'handler.py'


class EmbeddingHandlerTests(unittest.TestCase):
    def load_handler(self):
        self.engine_options = {}
        self.submitted_texts = []

        def engine(**options):
            self.engine_options.update(options)
            return SimpleNamespace(embed=self.embed)

        with patch.dict(sys.modules, {
            'vllm': SimpleNamespace(LLM=engine),
            'runpod': SimpleNamespace(serverless=SimpleNamespace(start=lambda config: None)),
        }):
            return runpy.run_path(str(HANDLER))['handler']

    def embed(self, texts):
        self.submitted_texts.extend(texts)
        return [SimpleNamespace(outputs=SimpleNamespace(
            embedding=[number + 1.0, 1.0] + [0.0] * 1022 + [100.0] * 1536
        )) for number in range(len(texts))]

    def test_h100_scheduler_receives_explicit_limits(self):
        self.load_handler()
        self.assertEqual(self.engine_options.get('max_num_seqs'), 512)
        self.assertEqual(self.engine_options.get('max_num_batched_tokens'), 65536)
        self.assertEqual(self.engine_options['gpu_memory_utilization'], 0.9)
        self.assertEqual(self.engine_options['max_model_len'], 8192)

    def test_512_embeddings_keep_order_text_and_normalized_matryoshka_dimensions(self):
        handler = self.load_handler()
        texts = [f'Passage {number}' for number in range(512)]
        output = handler({'input': {'texts': texts, 'is_query': False}})
        self.assertEqual(output['status'], 'success')
        self.assertEqual(self.submitted_texts, texts)
        self.assertEqual(len(output['embeddings']), 512)
        for number, vector in enumerate(output['embeddings']):
            self.assertEqual(len(vector), 1024)
            self.assertAlmostEqual(math.fsum(value * value for value in vector), 1.0)
            self.assertAlmostEqual(vector[0] / vector[1], number + 1.0)

    def test_query_instruction_is_applied_once(self):
        handler = self.load_handler()
        handler({'input': {'texts': ['Marque concernée'], 'is_query': True}})
        self.assertEqual(self.submitted_texts, [
            'Instruct: Given a web search query, retrieve relevant passages that answer the query\n'
            'Query: Marque concernée'
        ])


if __name__ == '__main__':
    unittest.main()
