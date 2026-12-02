// Fused scale calculation for ScaledQuant on an Apple GPU
// (common/compute_scale.h, mptorch::_compute_scale).
//
// Computes `s = ((1 / max(amax, eps)) * target) / 2^margin` in binary32 with
// exact subnormal-safe arithmetic (metal_div_rn, metal_mul_rn) and bit-level
// positive-finite and floor-pow2 checks so the result is bit-identical to
// compute_scale_cpu on every normal, subnormal, zero, infinite, and NaN input.
//
// Compiled after prelude.metal and one line naming `mpt_storage_t`
// (`float`, `half`, or `bfloat`), so there are only 3 pipelines in total.

kernel void mpt_compute_scale(device const mpt_storage_t *amax [[buffer(0)]],
                              device float *out [[buffer(1)]],
                              constant mptorch_mps::ComputeScaleLaunch &q [[buffer(2)]],
                              uint t [[thread_position_in_grid]])
{
    if (t >= q.n)
        return;
    const float a = mptorch_mps::to_carrier(amax[t]);
    const uint32_t aw = as_type<uint32_t>(a);
    // Positive and finite on the bits (immune to Apple GPU subnormal FTZ).
    if (aw == 0u || aw >= 0x7F800000u)
    {
        out[t] = 1.0f;
        return;
    }
    const uint32_t ew = as_type<uint32_t>(q.eps);
    const float clamped = (aw < ew) ? q.eps : a;
    const float inv = metal_div_rn(1.0f, clamped);
    float s = metal_mul_rn(inv, q.target);
    if (q.has_margin)
        s = metal_div_rn(s, q.margin_denom);
    const uint32_t sw = as_type<uint32_t>(s);
    if (sw == 0u || sw >= 0x7F800000u)
    {
        out[t] = 1.0f;
        return;
    }
    if (q.pow2)
    {
        const uint32_t pw =
            ((sw & 0x7F800000u) != 0u) ? (sw & 0xFF800000u) : (1u << (31u - metal::clz(sw)));
        s = as_type<float>(pw);
    }
    out[t] = s;
}
