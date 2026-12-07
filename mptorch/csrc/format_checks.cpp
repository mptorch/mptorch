// The out-of-line definitions of the op boundary's format checks, which
// common/format_host.h and common/stochastic_host.h declare. They are
// compiled here, once, rather than as inline functions in every translation
// unit that calls them, because the code of a check compiled into a unit
// moved the code GCC generated for the unrelated quantizer loops in the
// same unit (format_host.h's check_format says by how much).

#include "common/stochastic_host.h"

namespace mptorch
{
  void check_format(const Format &f, CarrierBits c, const char *op)
  {
    const bool magnitude = f.family == FormatFamily::FixedPoint;
    const int64_t room = significand_room(magnitude, c);
    const auto shown = [&f](int64_t v) { return Shown{v, f.narrowed}; };
    if (magnitude)
    {
      TORCH_CHECK(f.bits >= 1 && f.bits <= room, op, ": the format has ", shown(f.bits), " magnitude bits, but ",
                  c.name, " holds 1 to ", room);
      TORCH_CHECK(f.fl >= f.bits - EXP_LIMIT && f.fl <= EXP_LIMIT, op, ": the format's fl is ", shown(f.fl),
                  ", but with ", f.bits, " magnitude bits the kernels take ", f.bits - EXP_LIMIT, " to ",
                  EXP_LIMIT, ": they compute -fl and mag_bits - fl in an int, and need both between -2^30 and 2^30");
      return;
    }
    TORCH_CHECK(f.exp_bits >= 0 && f.exp_bits <= MAX_EXP_BITS, op, ": the format has ", shown(f.exp_bits),
                " exponent bits, but the kernels take 0 to ", MAX_EXP_BITS, ": they compute 1 << exp_bits in an int");
    TORCH_CHECK(f.bits >= 0 && f.bits <= room, op, ": the format has ", shown(f.bits), " stored mantissa bits, but ",
                c.name, " holds 0 to ", room);
    const int64_t top_field = (int64_t(1) << f.exp_bits) - 1;
    TORCH_CHECK(f.bias >= top_field - EXP_LIMIT && f.bias <= EXP_LIMIT + 1, op, ": the format's bias is ",
                shown(f.bias), ", but with ", f.exp_bits, " exponent bits the kernels take ", top_field - EXP_LIMIT,
                " to ", EXP_LIMIT + 1,
                ": they compute 1 - bias and 2^exp_bits - 1 - bias in an int, and need both between -2^30 and 2^30");
    if (f.family == FormatFamily::Superfp)
      TORCH_CHECK(f.normal_binades >= 1 && f.normal_binades <= top_field, op, ": the format has ",
                  shown(f.normal_binades), " normal binades, but a superfp format with ", f.exp_bits,
                  " exponent bits has 1 to ", top_field);
    if (f.family == FormatFamily::Ocp)
    {
      TORCH_CHECK(f.exp_bits >= 1, op, ": an OCP format needs at least 1 exponent bit, got ",
                  shown(f.exp_bits));
      const int64_t top_binade_codes = int64_t(1) << f.bits;
      TORCH_CHECK(f.reserved_codes >= 0 && f.reserved_codes <= top_binade_codes, op,
                  ": reserved_codes must be in [0, ", top_binade_codes, "] for a ", f.bits,
                  "-bit mantissa, got ", shown(f.reserved_codes));
    }
    // the saturation code (modes.h): a SaturationMode, plus 4 for the domain
    // that is not the mode's default
    const int64_t sat_none_finite = saturation_code(SaturationMode::SAT_NONE, Domain::FINITE);
    TORCH_CHECK(f.saturation_mode >= 0 && f.saturation_mode <= sat_none_finite &&
                    is_saturation_code(static_cast<int>(f.saturation_mode)),
                op, ": the format's saturation code is ", shown(f.saturation_mode),
                ", but a saturation code is 0, 1 or 2 (SAT_FINITE, SAT_PROPAGATE or SAT_NONE in its default "
                "domain), 4 (SAT_FINITE in the extended domain), 5 (SAT_PROPAGATE in the finite domain) or "
                "6 (SAT_NONE in the finite domain)");
    if (f.family == FormatFamily::BinaryK)
    {
      const int64_t last_subnormals = static_cast<int64_t>(SubnormalsMode::EXTENDED_NORMALS);
      TORCH_CHECK(f.subnormals_mode >= 0 && f.subnormals_mode <= last_subnormals, op,
                  ": the format's subnormals mode is ", shown(f.subnormals_mode),
                  ", but a SubnormalsMode is 0 to ", last_subnormals);
    }
  }

  void sr_check_prng(int64_t prng_bits, int64_t bits, bool magnitude, CarrierBits c, const char *op,
                     bool narrowed)
  {
    const int64_t most = significand_room(magnitude, c) - bits;
    TORCH_CHECK(prng_bits >= 0 && prng_bits <= most, op, ": prng_bits must be in [0, ", most, "] for ",
                magnitude ? "" : "a ", bits, magnitude ? " magnitude bits" : "-bit mantissa", " rounded in ",
                c.name, ", got ", Shown{prng_bits, narrowed});
  }

  void check_quantizer_format(const Format &f, CarrierBits c, int64_t prng_bits, int64_t round_mode,
                              const char *op)
  {
    TORCH_CHECK(is_round_mode(round_mode), op, ": ", round_mode, " is not a RoundMode");
    check_format(f, c, op);
    if (is_stochastic_mode(round_mode))
      sr_check_prng(prng_bits, f.bits, f.family == FormatFamily::FixedPoint, c, op);
  }
} // namespace mptorch
