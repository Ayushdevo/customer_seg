import unittest
from types import SimpleNamespace
from customer_seg.ai import generate_strategy,AIServiceError


class StrategyBlankBlocksTest(unittest.TestCase):
    def test_only_meaningful_visible_blocks_are_joined(self):
        llm=SimpleNamespace(invoke=lambda prompt:SimpleNamespace(content=[
            '  first  ', ' ', {'type':'text','text':'hidden','thought':True},
            {'type':'text','text':' second '}, {'type':'text','text':'  '}]))
        self.assertEqual(generate_strategy(llm,'prompt'),'first\nsecond')
        llm.invoke=lambda prompt:SimpleNamespace(content=['  ',{'type':'text','text':' '}])
        with self.assertRaises(AIServiceError):
            generate_strategy(llm,'prompt')
