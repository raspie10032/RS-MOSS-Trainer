"""CPU regressions for the variable-rank export and split transfer helpers."""
from types import SimpleNamespace
import unittest
import torch

from rs_moss.ada.bw_copy import copy
from rs_moss.alpha_export import AlphaExportMixin


class ExportStub:
    def _save_model(self, *, args, unwrapped_nw, save_dtype, fail=False):
        if fail:
            raise RuntimeError("export interrupted")
        state = unwrapped_nw.state_dict()
        return state if save_dtype is None else {k: t.to(save_dtype) for k, t in state.items()}


class Export(AlphaExportMixin, ExportStub):
    pass


class ProfileTests(unittest.TestCase):
    def test_split_copy_preserves_flat_buffer_and_partial_tail(self):
        data = torch.arange(53, dtype=torch.bfloat16)
        for limit in (0, 8, 106, 108):
            output = torch.zeros_like(data)
            copy(output, data, limit)
            self.assertTrue(torch.equal(output, data))

    def test_alpha_export_preserves_live_state_and_removes_hook(self):
        for value in (32., 24.5, 19.1):
            model = torch.nn.Sequential(torch.nn.Linear(3, 2))
            model[0].register_buffer("alpha", torch.tensor(value))
            args = SimpleNamespace(network_alpha=value)
            with self.assertRaisesRegex(RuntimeError, "export interrupted"):
                Export()._save_model(args=args, unwrapped_nw=model, save_dtype=torch.bfloat16, fail=True)
            self.assertEqual(model.state_dict()["0.weight"].dtype, torch.float32)
            state = Export()._save_model(args=args, unwrapped_nw=model, save_dtype=torch.bfloat16)
            self.assertEqual(state["0.weight"].dtype, torch.bfloat16)
            self.assertTrue(torch.equal(state["0.alpha"].float(), model[0].alpha))
            self.assertEqual(model.state_dict()["0.weight"].dtype, torch.float32)
