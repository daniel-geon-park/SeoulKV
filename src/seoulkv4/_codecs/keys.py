"""Query-independent four-plane key encoding."""

import torch


def _pack_lowbits(values, bits):
    """Pack coordinate codes little-endian within each byte."""
    per_byte = 8 // bits
    if values.shape[-1] % per_byte:
        raise ValueError("head dimension is not packable")
    grouped = values.to(torch.int16).reshape(*values.shape[:-1], -1, per_byte)
    shifts = torch.arange(per_byte, dtype=torch.int16) * bits
    return (grouped << shifts).sum(dim=-1).to(torch.uint8).contiguous()


def quantize_key_codes(keys, scale):
    """Compute the nested 8-bit midrise code at positive FP32 column scales."""
    # (x + a) / (2a / 256) can overflow for finite BF16 inputs. Halve both
    # operands before adding so even x = a = BF16_MAX stays finite.
    shifted = torch.add(scale * 0.5, keys, alpha=0.5)
    return (shifted / (scale / 256)).floor().clamp(0, 255).to(torch.uint8)


def _stage15_key_codec(k):
    """Quantize host keys independently of the query."""
    kf = k.float()
    scales = kf.abs().amax(dim=1).clamp_min(1e-9)
    code8 = quantize_key_codes(kf, scales[:, None, :]).contiguous()
    return {"code8": code8, "scales": scales.contiguous()}


def encode_planes(codec, n_conc, n_kv_heads):
    code8 = codec["code8"]
    _, context, d = code8.shape
    slots = n_conc * n_kv_heads
    slot_heads = torch.arange(slots) % n_kv_heads
    return {
        "prefix2_token": _pack_lowbits(code8 >> 6, 2)[slot_heads].reshape(
            slots * context, d // 4
        ),
        "residual2": _pack_lowbits((code8 >> 4) & 3, 2)[slot_heads].reshape(
            slots * context, d // 4
        ),
        "residual4": _pack_lowbits(code8 & 15, 4)[slot_heads].reshape(
            slots * context, d // 2
        ),
    }
