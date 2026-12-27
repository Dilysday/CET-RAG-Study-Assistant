import unittest
from core import retrieve, tokens, build_prompt, read_json


class TestCore(unittest.TestCase):
    def test_tokenizer(self):
        self.assertIn('affect',tokens('Affect 影响'))
        self.assertIn('影响',tokens('Affect 影响'))

    def test_known_sources(self):
        for query,task,expected in [('affect 和 effect 区别','vocab','K01'),
                                    ('Yesterday I go to library','grammar','K06'),
                                    ('议论文作文结构','writing','K10')]:
            self.assertIn(expected,[d['id'] for d in retrieve(query,task)])

    def test_ablation(self):
        docs=retrieve('affect effect','vocab')
        self.assertIn('[K01]',build_prompt('vocab','affect effect',docs,True))
        self.assertNotIn('[K01]',build_prompt('vocab','affect effect',[],False))

    def test_ids_unique(self):
        entries=read_json('knowledge.json')
        self.assertEqual(len(set(d['id'] for d in entries)),len(entries))

if __name__=='__main__':unittest.main()
