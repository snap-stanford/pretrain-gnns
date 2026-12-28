import sys
import unittest
from pathlib import Path

import torch
from torch import nn

from chem.model import GNN as ChemGNN

# bio.model uses sibling imports when run from the bio directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bio"))
try:
    from bio.model import GNN as BioGNN
finally:
    sys.path.pop(0)


class Shift(nn.Module):
    def forward(self, x, edge_index, edge_attr):
        return x + 1


class JumpingKnowledgeTest(unittest.TestCase):
    def test_sum_keeps_every_node_and_leaves_inputs_alone(self):
        x = torch.arange(12, dtype=torch.float).view(3, 4)
        model = BioGNN(2, 4, JK="sum")
        model.gnns = nn.ModuleList([Shift(), Shift()])
        expected = (x + 1) + (x + 2)
        actual = model(x, None, None)
        self.assertEqual(tuple(x.size()), (3, 4))
        self.assertTrue(torch.equal(actual, expected))

    def test_include_initial_embeddings_in_sum(self):
        x = torch.tensor([[1, 0], [2, 1], [3, 2]])
        model = ChemGNN(2, 4, JK="sum")
        model.gnns = nn.ModuleList([Shift(), Shift()])
        model.batch_norms = nn.ModuleList([nn.Sequential(), nn.Sequential()])
        initial = model.x_embedding1(x[:, 0]) + model.x_embedding2(x[:, 1])
        first = torch.relu(initial + 1)
        last = first + 1
        actual = model(x, None, None)
        self.assertEqual(tuple(actual.size()), (3, 4))
        self.assertTrue(torch.allclose(actual, initial + first + last))

    def test_max_does_not_reshape_tensors_saved_for_backward(self):
        x = torch.tensor([[1, 0], [2, 1], [3, 2]])
        model = ChemGNN(2, 4, JK="max")
        model.gnns = nn.ModuleList([Shift(), Shift()])
        model.batch_norms = nn.ModuleList([nn.Sequential(), nn.Sequential()])
        with torch.no_grad():
            model.x_embedding1.weight.zero_()
            model.x_embedding2.weight.zero_()
        actual = model(x, None, None)
        self.assertTrue(torch.equal(actual, torch.full((3, 4), 2.0)))
        actual.sum().backward()
        self.assertTrue(torch.equal(model.x_embedding1.weight.grad[1:4], torch.ones(3, 4)))


if __name__ == "__main__":
    unittest.main()
