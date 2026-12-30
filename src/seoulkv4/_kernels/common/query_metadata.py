"""Query norm/sum layout and the status shared with Stage 1.5."""

PAGE_BYTES = 64
HEADS = 4
SUM_WORD_OFFSET = HEADS
NONFINITE_QUERY = 1 << 8  # Low bits belong to Stage 1.5 ingestion.


def scaled_norm(q, lam):
    """Host reference for QueryPrepare and standalone Coarse metadata."""
    import torch

    q = q.float()
    factor = torch.as_tensor(lam, dtype=q.dtype, device=q.device)
    norm = q.norm(dim=-1)
    out = norm * factor
    # Preserve ordinary FP32 results. Only exceptional squared sums need
    # a wider exponent range, including a norm above FP32_MAX times zero.
    exceptional = ~torch.isfinite(norm) | (norm < 2.0**-51)
    if exceptional.any():
        out[exceptional] = (
            q[exceptional].double().norm(dim=-1)
            * factor.expand_as(norm)[exceptional].double()
        ).float()
    return out


def query_sum(q):
    """Preserve ordinary FP32 reduction and recover overflow cancellation."""
    import math

    import torch

    q = q.float()
    sums = q.sum(dim=-1)
    bad = ~torch.isfinite(sums)
    if bad.any():
        # Input validation requires finite BF16 coordinates. Use an accurate
        # wider reduction even if large opposite terms hide a tiny residual.
        sums[bad] = torch.tensor(
            [math.fsum(row) for row in q[bad].tolist()],
            dtype=torch.float64,
            device=q.device,
        ).float()
    return sums


def allocate_status(tt, device, slots):
    import torch

    return tt.from_torch(
        torch.zeros(slots, 16, dtype=torch.int32),
        device=device,
        dtype=tt.uint32,
        layout=tt.ROW_MAJOR_LAYOUT,
        memory_config=tt.L1_MEMORY_CONFIG,
    )


def check_query_errors(report):
    invalid = [i for i, (_, error) in enumerate(report) if error & NONFINITE_QUERY]
    if invalid:
        raise RuntimeError(f"TTNN BF16 Q must be finite (invalid KV groups {invalid})")


def cpp_defines():
    return (
        f"#define SKV4_QUERY_SUM_WORD_OFFSET {SUM_WORD_OFFSET}\n"
        f"#define SKV4_NONFINITE_QUERY {NONFINITE_QUERY}u\n"
    )
