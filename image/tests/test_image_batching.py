import types
import unittest

import torch

from baselines.demo_sd_ace import StableDiffusionACEPipelineWrapper


class _Scheduler:
    @staticmethod
    def scale_model_input(value, timestep):
        del timestep
        return value


class _Backbone:
    def __init__(self):
        self.batch_sizes = []

    def __call__(self, *, sample, timestep, encoder_hidden_states):
        del timestep
        self.batch_sizes.append(int(sample.shape[0]))
        offset = encoder_hidden_states[:, 0, 0].reshape(-1, 1, 1, 1)
        return types.SimpleNamespace(sample=sample + offset)


class ImageBatchingTest(unittest.TestCase):
    def test_predict_pair_chunks_without_changing_order(self):
        wrapper = object.__new__(StableDiffusionACEPipelineWrapper)
        wrapper.scheduler = _Scheduler()
        wrapper.backbone = _Backbone()
        wrapper._model_pair_batch_size = 2
        wrapper._profile_runtime_enabled = False
        latents = torch.arange(5.0).reshape(5, 1, 1, 1)
        unconditional = torch.arange(10.0, 15.0).reshape(5, 1, 1)
        conditional = torch.arange(20.0, 25.0).reshape(5, 1, 1)
        predicted_u, predicted_c = wrapper._predict_pair(
            latents,
            torch.tensor(1),
            unconditional,
            conditional,
        )
        torch.testing.assert_close(
            predicted_u.flatten(), latents.flatten() + unconditional.flatten()
        )
        torch.testing.assert_close(
            predicted_c.flatten(), latents.flatten() + conditional.flatten()
        )
        self.assertEqual(wrapper.backbone.batch_sizes, [4, 4, 2])


if __name__ == "__main__":
    unittest.main()
