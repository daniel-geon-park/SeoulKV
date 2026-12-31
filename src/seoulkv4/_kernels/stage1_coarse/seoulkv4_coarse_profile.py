"""Explicit opt-in source generation for the live Coarse program."""

import os

from seoulkv4._kernels.codegen import coarse


def sources(
    *,
    select=True,
    debug_heads=False,
    profile=None,
    wait_query=False,
    head_dim=256,
    live_mask=15,
    cached=False,
):
    if profile is None:
        profile = os.environ.get("SKV4_COARSE_PROFILE") == "1"
    return (
        coarse.reader(
            select=select,
            debug_heads=debug_heads,
            cached=cached,
            profile=profile,
            wait_query=wait_query,
            head_dim=head_dim,
        ),
        coarse.compute(
            select=select,
            debug_heads=debug_heads,
            cached=cached,
            profile=profile,
            head_dim=head_dim,
            live_mask=live_mask,
        ),
        coarse.writer(
            select=select, debug_heads=debug_heads, cached=cached, profile=profile
        ),
    )
