"""Optional native routing metadata survives readback and validates strictly."""

from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from seoulkv4._codecs import native
from seoulkv4._codecs.native import validate_routing
from seoulkv4._native import snapshot
from seoulkv4._spec import CellSpec, IndexSpec


def route():
    return dict(
        codec="frozen-hierarchical-v1",
        coarse_centroids=torch.ones(2, 256, dtype=torch.bfloat16),
        fine_centroids=torch.ones(32, 256, dtype=torch.bfloat16),
        coarse_offsets=(0, 16, 32),
        fine_inverse=torch.arange(32, dtype=torch.int32).reshape(2, 16),
    )


class NativeRoutingMetadataTest(unittest.TestCase):
    def test_snapshot_and_validation(self):
        routes = [route() for _ in range(4)]
        spec = SimpleNamespace(
            cells=[SimpleNamespace(ncentroids=32) for _ in range(4)],
            postings=[{} for _ in range(4)],
        )

        class FakeTT:
            fp8_e4m3 = torch.float8_e4m3fn

            @staticmethod
            def synchronize_device(_):
                pass

            @staticmethod
            def to_torch(value):
                return value.clone()

        buffers = dict(
            routing=routes,
            residual2=torch.zeros(4, 64, dtype=torch.uint8),
            residual4=torch.zeros(4, 128, dtype=torch.uint8),
            postings=[{} for _ in range(4)],
            posting_bounds=[],
        )
        restored = snapshot(FakeTT, object(), buffers, spec)["routing"]
        self.assertEqual(restored[0]["coarse_offsets"], [0, 16, 32])
        self.assertEqual(restored[0]["coarse_centroids"].dtype, torch.float32)
        validate_routing(spec, restored)
        damaged = [dict(row) for row in restored]
        damaged[0]["fine_inverse"] = damaged[0]["fine_inverse"].clone()
        damaged[0]["fine_inverse"][0, 0] = 1
        with self.assertRaisesRegex(ValueError, "routing values"):
            validate_routing(spec, damaged)

        archive_spec = IndexSpec(
            tuple(CellSpec(6400, 128, 6144, 32, 16, 0.0625) for _ in range(4)),
            tuple({} for _ in range(4)),
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "routing.npz"
            # Isolate serialization here; the full native payload has its own validator.
            with patch.object(native, "validate"):
                native.dump(path, archive_spec, {"routing": restored})
                loaded_spec, loaded_payload = native.load(path)
        self.assertEqual(loaded_spec, archive_spec)
        validate_routing(loaded_spec, loaded_payload["routing"])
        torch.testing.assert_close(
            loaded_payload["routing"][0]["fine_centroids"],
            restored[0]["fine_centroids"], rtol=0, atol=0,
        )


if __name__ == "__main__":
    unittest.main()
