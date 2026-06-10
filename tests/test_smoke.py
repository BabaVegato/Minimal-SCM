import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from scm.model import SCMLinear, ScaledCNNSCM, set_seed


class ScaledCNNSCMSmokeTest(unittest.TestCase):
    def test_gaussian_scm_layer_routes_and_backpropagates(self):
        set_seed(1)
        layer = SCMLinear(
            8,
            16,
            num_modules=4,
            routing_temperature=0.3,
            gaussian_temperature=1.0,
            gaussian_sigma_budget_factor=1.25,
            gaussian_width_temperature=1.0,
        )
        inputs = torch.randn(5, 8)
        outputs = layer(inputs)
        self.assertEqual(outputs.shape, (5, 16))
        loss = outputs.pow(2).mean() + layer.current_H_sample - layer.current_H_batch
        loss.backward()
        self.assertIsNotNone(layer.layer.weight.grad)
        self.assertEqual(layer.get_module_memberships().shape, (16, 4))

    def test_scaled_cnn_training_step(self):
        set_seed(2)
        model = ScaledCNNSCM(
            num_classes=100,
            hidden=64,
            num_modules=4,
            routing_layers=["fc2"],
        )
        images = torch.randn(4, 3, 32, 32)
        labels = torch.randint(0, 100, (4,))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()

        logits = model(images)
        self.assertEqual(logits.shape, (4, 100))
        loss = criterion(logits, labels) + 0.1 * model.routing_loss()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        stats = model.get_routing_stats()
        self.assertTrue(stats["fc2"]["active"])
        self.assertFalse(stats["fc1"]["active"])
        self.assertIn("gaussian_sigmas", stats["fc2"])


if __name__ == "__main__":
    unittest.main()
