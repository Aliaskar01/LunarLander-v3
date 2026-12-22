"""Targeted checks for Bellman masking, replay safety and reproducibility."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from agent import AgentConfig, DQNAgent
from array_replay import ReplayBuffer
from experiment import setup, evaluate, load_agent, TEST_SEEDS, VALIDATION_SEEDS, TRAIN_SEEDS


class CorrectnessTests(unittest.TestCase):
    def setUp(self):
        setup(42)

    def test_terminal_mask_preserves_nonterminal_bootstrap(self):
        a=DQNAgent(2,2,AgentConfig(batch_size=2,memory_size=8,hidden_size=8,gamma=.5),torch.device('cpu'),1)
        with torch.no_grad():
            for p in a.policy_network.parameters(): p.zero_()
            for p in a.target_network.parameters(): p.zero_()
            a.target_network.network[-1].bias.fill_(2.)
        s=np.zeros(2,np.float32)
        a.remember(s,0,1.,s,True)   # target = 1, Huber loss = 0.5
        a.remember(s,0,1.,s,False)  # target = 1 + 0.5*2 = 2, loss = 1.5
        self.assertAlmostEqual(a.learn(),1.,places=6)

    def test_buffer_copies_input_and_wraps(self):
        b=ReplayBuffer(2,1)
        s=np.zeros(2,np.float32)
        b.push(s,0,1.,s,False)
        s[:]=99
        self.assertTrue(np.all(b.states[0]==0))
        b.push(s,1,2.,s,True); b.push(s,1,3.,s,True)
        self.assertEqual(len(b),2)
        rewards=b.sample(2,torch.device('cpu'))[2].numpy().ravel()
        self.assertEqual(set(rewards),{2.,3.})

    def test_checkpoint_round_trip(self):
        a=DQNAgent(8,4,AgentConfig(),torch.device('cpu'),1)
        state=np.arange(8,dtype=np.float32)/10
        expected=a.select_action(state,False)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.pth'
            a.save(path,{'training_seed':1})
            restored,meta=load_agent(path)
            self.assertEqual(expected,restored.select_action(state,False))
            self.assertEqual(meta['training_seed'],1)
            for p,q in zip(a.policy_network.parameters(),restored.policy_network.parameters()):
                self.assertTrue(torch.equal(p,q))

    def test_seed_splits_do_not_overlap(self):
        train=set().union(*(set(range(s*100_000+1,s*100_000+1501)) for s in TRAIN_SEEDS))
        self.assertFalse(train & set(TEST_SEEDS))
        self.assertFalse(train & set(VALIDATION_SEEDS))
        self.assertFalse(set(TEST_SEEDS) & set(VALIDATION_SEEDS))

    def test_baseline_evaluation_is_repeatable(self):
        for policy in ['heuristic','random']:
            self.assertEqual(evaluate(None,[9_100_000],policy),evaluate(None,[9_100_000],policy))


if __name__=='__main__':
    unittest.main(verbosity=2)
