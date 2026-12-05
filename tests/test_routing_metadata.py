"""Frozen hierarchical routing survives physical centroid remap and archive IO."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
import torch.nn.functional as F

from seoulkv4._codecs.index import dump_index, load_index, validate_static_cell
from seoulkv4._index_build import build_stage1_cell


class RoutingMetadataTest(unittest.TestCase):
    def test_frozen_route_reconstructs_prompt_memberships_after_roundtrip(self):
        torch.set_num_threads(1)
        gen = torch.Generator().manual_seed(1206)
        keys = torch.randn(512, 256, generator=gen).bfloat16()
        cell = build_stage1_cell(
            keys, p=16, lam=0.0625, seed=7, r0=8, r1=504,
            coarse_clusters=16, iters=2,
        )
        self.assertEqual(cell["routing_codec"], "frozen-hierarchical-v1")
        self.assertEqual(cell["routing_coarse_offsets"].shape,
                         (len(cell["routing_coarse_centroids"]) + 1,))
        self.assertEqual(cell["routing_fine_ids"].numel(), len(cell["centroids"]))
        validate_static_cell(cell)
        damaged = dict(cell, routing_fine_ids=cell["routing_fine_ids"].clone())
        damaged["routing_fine_ids"][0] = damaged["routing_fine_ids"][1]
        with self.assertRaisesRegex(ValueError, "routing metadata"):
            validate_static_cell(damaged)
        with TemporaryDirectory() as directory:
            archive = Path(directory) / "index.npz"
            dump_index(archive, [cell], {})
            loaded, _ = load_index(archive)
        restored = loaded[0]
        for name in (
            "routing_coarse_centroids", "routing_fine_centroids",
            "routing_coarse_offsets", "routing_fine_ids",
        ):
            torch.testing.assert_close(restored[name], cell[name], rtol=0, atol=0)

        coarse = F.normalize(restored["routing_coarse_centroids"].float(), dim=-1)
        fine = F.normalize(restored["routing_fine_centroids"].float(), dim=-1)
        starts = restored["routing_coarse_offsets"].long()
        physical = restored["routing_fine_ids"].long()
        offsets, values = restored["offsets"].long(), restored["values"].long()
        actual = {token: set() for token in range(8, 504)}
        for cluster in range(len(fine)):
            for token in values[offsets[cluster]:offsets[cluster + 1]].tolist():
                actual[token].add(cluster)
        for token in range(8, 504):
            key = F.normalize(keys[token].float(), dim=0)
            bucket = int((coarse @ key).argmax())
            candidates = physical[starts[bucket]:starts[bucket + 1]]
            self.assertGreaterEqual(len(candidates), 2)
            scores = fine[candidates] @ key
            selected = set(candidates[torch.topk(scores, 2).indices].tolist())
            self.assertEqual(selected, actual[token])


if __name__ == "__main__":
    unittest.main()
