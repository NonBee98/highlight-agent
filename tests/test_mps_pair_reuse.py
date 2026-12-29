"""Small no-model fixtures for the one-entry cache; actual timing comes from the Apple Silicon harness."""
from types import SimpleNamespace as NS
import unittest
from highlight_agent.agent.wemm_worker import _reuse_pair_features


class _Array:
    def __init__(self, values, device='cpu', size=None):
        self.values = list(values)
        self.dtype = 'BF16'
        self.device = NS(type='cpu') if device == 'cpu' else device
        self.shape = (len(values),)
        self.size = size or len(values)

    def numel(self):
        return self.size

    def contiguous(self):
        return self

    def detach(self):
        return self

    def clone(self):
        return _Array(self.values, 'cpu' if hasattr(self.device, 'type') else self.device, self.size)


class _Core:
    def __init__(self):
        self.calls = 0

    def get_image_features(self, pixels, positions, **kwargs):
        self.calls += 1
        return NS(pooler_output=(_Array([sum(pixels.values)], 'mps:0'),))


class TestPairCache(unittest.TestCase):
    def setUp(self):
        self.torch = NS(is_inference_mode_enabled=lambda: True, equal=lambda x, y: x.values == y.values)
        self.core = _Core()
        self.model = NS(model=self.core, device='mps:0', training=False, dtype='BF16')
        self.grid = [[1, 34, 42]]
        self.data = {'pixel_values': _Array([1, 2, 4]), 'image_grid_thw': self.grid}

    def visit(self, question='A'):
        pixels = self.data['pixel_values']
        with _reuse_pair_features(self.torch, self.model, self.data, self.grid) as hit:
            obs = self.core.get_image_features(_Array(pixels.values, 'mps:0'), self.grid, return_dict=True)
            score = obs.pooler_output[0].values[0] * (1 if question == 'A' else -1)
        self.assertNotIn('get_image_features', vars(self.core))
        return hit, score

    def test_new_prompt_reuses_only_vision(self):
        self.assertEqual(self.visit(), (False, 7))
        self.assertEqual(self.visit('B'), (True, -7))
        self.assertEqual(self.core.calls, 1)

    def test_changed_pixels_and_one_entry_eviction(self):
        self.visit()
        self.data['pixel_values'].values[2] = 5
        self.assertEqual(self.visit(), (False, 8))
        self.data['pixel_values'].values[2] = 4
        self.assertEqual(self.visit(), (False, 7))
        self.assertEqual(self.core.calls, 3)

    def test_row_order_grid_and_dtype_sensitive(self):
        self.visit()
        self.data['pixel_values'].values.reverse()
        self.assertFalse(self.visit()[0])
        self.grid[0][1] = 26
        self.assertFalse(self.visit()[0])
        self.data['pixel_values'].dtype = 'FP32'
        self.assertFalse(self.visit()[0])

    def test_no_cross_model_or_task(self):
        self.visit()
        self.core._pair_pool = None
        self.assertFalse(self.visit()[0])
        self.model.model = self.core = _Core()
        self.assertFalse(self.visit()[0])

    def test_failure_drops_cache_and_restores_method(self):
        self.visit()
        with self.assertRaisesRegex(RuntimeError, 'test abort'):
            with _reuse_pair_features(self.torch, self.model, self.data, self.grid) as hit:
                self.assertTrue(hit)
                raise RuntimeError('test abort')
        self.assertIsNone(self.core._pair_pool)
        self.assertFalse(self.visit()[0])

    def test_malformed_second_forward_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, 'unexpected invocation'):
            with _reuse_pair_features(self.torch, self.model, self.data, self.grid):
                for _ in range(2):
                    self.core.get_image_features(_Array([1, 2, 4], 'mps:0'), self.grid, return_dict=True)
        self.assertIsNone(self.core._pair_pool)
        self.assertNotIn('get_image_features', vars(self.core))

    def test_unexpected_grid_branch_does_not_retain(self):
        with self.assertRaisesRegex(RuntimeError, 'unexpected image path'):
            with _reuse_pair_features(self.torch, self.model, self.data, self.grid):
                pass
        self.assertNotIn('get_image_features', vars(self.core))
        self.assertIsNone(self.core._pair_pool)

    def test_fallback_for_other_devices_and_training(self):
        for device in ('cpu', 'cuda:0'):
            self.model.device = device
            self.assertFalse(self.visit()[0])
        self.model.device = 'mps:0'
        self.model.training = True
        self.assertFalse(self.visit()[0])
        self.model.training = False
        self.torch.is_inference_mode_enabled = lambda: False
        self.assertFalse(self.visit()[0])
        self.assertFalse(hasattr(self.core, '_pair_pool'))

    def test_uncacheable_call_evicts_the_last_image(self):
        self.visit()
        self.data['pixel_values'].size = 3_000_001
        self.assertFalse(self.visit()[0])
        self.data['pixel_values'].size = 3
        self.assertFalse(self.visit()[0])
        self.assertEqual(self.core.calls, 3)

    def test_size_limit_and_unrecognized_hook_bypass(self):
        self.data['pixel_values'].size = 3_000_001
        self.assertFalse(self.visit()[0])
        self.data['pixel_values'].size = 3
        saved = self.core.get_image_features
        self.core.get_image_features = saved
        with _reuse_pair_features(self.torch, self.model, self.data, self.grid) as hit:
            self.assertFalse(hit)
            self.assertIs(self.core.get_image_features, saved)
        self.assertFalse(hasattr(self.core, '_pair_pool'))


if __name__ == '__main__':
    unittest.main()
