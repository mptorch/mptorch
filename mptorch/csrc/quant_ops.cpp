// The mptorch op library: the Python module's entry point, and the schema of
// every op, declared once here and implemented per backend elsewhere.

#include "quant_ops.h"
#include <Python.h>
#include <torch/library.h>

// The extension is loaded as the Python module mptorch._C, so it needs a
// module initializer, but the module itself is empty: the ops are reached
// through torch.ops.mptorch.<op>, which the TORCH_LIBRARY block below
// registers with the dispatcher when the shared object is loaded. Importing
// mptorch._C is what triggers that load.
extern "C"
{
  PyObject *PyInit__C(void)
  {
    static struct PyModuleDef module_def = {
        PyModuleDef_HEAD_INIT,
        "_C",
        NULL,
        -1,
        NULL,
    };
    return PyModule_Create(&module_def);
  }
}

// The schema of each op, in TorchScript schema syntax. The dispatcher
// parses these to type-check calls from Python, and each backend then binds
// an implementation under its own dispatch key with TORCH_LIBRARY_IMPL
// (cpu/cpu_ops.cpp, cuda/cuda_ops_{conv,gemm,quant}.cpp, mps/mps_ops.cpp,
// meta/meta_ops.cpp, autograd_ops.cpp). The mode arguments are ints, not strings: they carry the
// RoundMode, SaturationMode and SubnormalsMode values of common/modes.h,
// which mptorch.number mirrors one to one on the Python side. The *_mixed
// ops take int[] lists with one entry per palette slot, and a prec_idx
// tensor holding each output element's slot index.
//
// The four ops whose name ends in an underscore write their argument, and
// say so with `Tensor(a!)` on it. That annotation is what lets the
// ADInplaceOrView kernel (autograd_ops.cpp) increment the tensor's version
// counter, and what torch.compile's functionalization reads. They return
// nothing, where ATen's own in-place ops return their argument: Inductor
// (torch 2.15) took a custom op's returned argument for a buffer of its own,
// handed the argument's memory to a later kernel while that return was still
// in use, and so returned overwritten values from compiled code. The Python
// wrappers return the argument.
//
// The four *_accumulated ops are the single-format GEMMs under an accumulate
// algorithm other than NAIVE (common/gemm_accumulate.h): their twin's
// arguments, then a block size and an outer format, spelled as the family
// spells a format. They are ops of their own, rather than nine more
// arguments on the four ops they extend, because an argument costs every
// call that does not use it: with the nine appended and defaulted, a NAIVE
// call measured 1.0-1.4 us slower through torch.ops, a tenth of the whole
// call. The four *_mixed ops are NAIVE only.
TORCH_LIBRARY(mptorch, m)
{
  // Tags. Every op passes torch.library.opcheck (tests/test_fake_kernels.py),
  // which is what pt2_compliant_tag declares. An op that takes round_mode
  // draws its RNG state from the default generator under SR, so
  // torch.compile must not merge two identical calls of it:
  // nondeterministic_seeded is what makes a custom op impure to its common
  // subexpression elimination.
  const std::vector<at::Tag> plain = {at::Tag::pt2_compliant_tag};
  const std::vector<at::Tag> seeded = {at::Tag::nondeterministic_seeded,
                                       at::Tag::pt2_compliant_tag};
  m.def("binaryK_quant(Tensor a, int K, int P, "
        "int bias, int prng_bits, bool is_signed, "
        "int round_mode, int saturation_mode, int subnormals_mode) -> Tensor", seeded);
  m.def("superfp_quant(Tensor a, int man_bits, int exp_bits, int normal_binades, "
        "int bias, int prng_bits, bool is_signed, "
        "int round_mode, int saturation_mode) -> Tensor", seeded);
  m.def("fixedpoint_quant(Tensor a, int wl, int fl, "
        "int prng_bits, bool is_signed, bool symmetric, "
        "int round_mode) -> Tensor", seeded);
  m.def("ocp_quant(Tensor a, int man_bits, int exp_bits, int bias, int reserved_codes, "
        "int prng_bits, int round_mode, int saturation_mode, bool preserve_neg_zero) -> Tensor",
        seeded);
  m.def("binaryK_quant_(Tensor(a!) a, int K, int P, "
        "int bias, int prng_bits, bool is_signed, "
        "int round_mode, int saturation_mode, int subnormals_mode) -> ()", seeded);
  m.def("superfp_quant_(Tensor(a!) a, int man_bits, int exp_bits, int normal_binades, "
        "int bias, int prng_bits, bool is_signed, "
        "int round_mode, int saturation_mode) -> ()", seeded);
  m.def("fixedpoint_quant_(Tensor(a!) a, int wl, int fl, "
        "int prng_bits, bool is_signed, bool symmetric, "
        "int round_mode) -> ()", seeded);
  m.def("ocp_quant_(Tensor(a!) a, int man_bits, int exp_bits, int bias, int reserved_codes, "
        "int prng_bits, int round_mode, int saturation_mode, bool preserve_neg_zero) -> ()",
        seeded);
  m.def("narrow_float64(Tensor a, ScalarType dtype) -> Tensor", plain);
  m.def("_compute_scale(Tensor amax, float target, int margin, float eps, bool pow2, "
        "ScalarType out_dtype) -> Tensor", plain);
  m.def("custom_matmul_binaryK(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "int mul_K, int mul_P, int mul_bias, bool mul_is_signed, "
        "bool accumulate_quant, int acc_K, int acc_P, int acc_bias, bool acc_is_signed, "
        "int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int mul_subnormals_mode, "
        "int acc_saturation_mode, int acc_subnormals_mode, "
        "int mul_prng_bits, int acc_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_superfp(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "int mul_man_bits, int mul_exp_bits, int mul_normal_binades, int mul_bias, bool mul_is_signed, "
        "bool accumulate_quant, int acc_man_bits, int acc_exp_bits, int acc_normal_binades, "
        "int acc_bias, bool acc_is_signed, "
        "int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int acc_saturation_mode, "
        "int mul_prng_bits, int acc_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_binaryK_fma(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "bool fma_quant, int fma_K, int fma_P, int fma_bias, bool fma_is_signed, "
        "int accumulate_algorithm, int round_mode, int fma_saturation_mode, "
        "int fma_subnormals_mode, int fma_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_superfp_fma(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "bool fma_quant, int fma_man_bits, int fma_exp_bits, int fma_normal_binades, "
        "int fma_bias, bool fma_is_signed, "
        "int accumulate_algorithm, int round_mode, int fma_saturation_mode, "
        "int fma_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_binaryK_accumulated(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "int mul_K, int mul_P, int mul_bias, bool mul_is_signed, "
        "bool accumulate_quant, int acc_K, int acc_P, int acc_bias, bool acc_is_signed, "
        "int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int mul_subnormals_mode, "
        "int acc_saturation_mode, int acc_subnormals_mode, "
        "int mul_prng_bits, int acc_prng_bits, "
        "int block_size, bool outer_quant, int outer_K, int outer_P, int outer_bias, "
        "bool outer_is_signed, int outer_saturation_mode, int outer_subnormals_mode, "
        "int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_superfp_accumulated(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "int mul_man_bits, int mul_exp_bits, int mul_normal_binades, int mul_bias, bool mul_is_signed, "
        "bool accumulate_quant, int acc_man_bits, int acc_exp_bits, int acc_normal_binades, "
        "int acc_bias, bool acc_is_signed, "
        "int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int acc_saturation_mode, "
        "int mul_prng_bits, int acc_prng_bits, "
        "int block_size, bool outer_quant, int outer_man_bits, int outer_exp_bits, "
        "int outer_normal_binades, int outer_bias, bool outer_is_signed, "
        "int outer_saturation_mode, int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_binaryK_fma_accumulated(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "bool fma_quant, int fma_K, int fma_P, int fma_bias, bool fma_is_signed, "
        "int accumulate_algorithm, int round_mode, int fma_saturation_mode, "
        "int fma_subnormals_mode, int fma_prng_bits, "
        "int block_size, bool outer_quant, int outer_K, int outer_P, int outer_bias, "
        "bool outer_is_signed, int outer_saturation_mode, int outer_subnormals_mode, "
        "int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_superfp_fma_accumulated(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "bool fma_quant, int fma_man_bits, int fma_exp_bits, int fma_normal_binades, "
        "int fma_bias, bool fma_is_signed, "
        "int accumulate_algorithm, int round_mode, int fma_saturation_mode, "
        "int fma_prng_bits, "
        "int block_size, bool outer_quant, int outer_man_bits, int outer_exp_bits, "
        "int outer_normal_binades, int outer_bias, bool outer_is_signed, "
        "int outer_saturation_mode, int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_binaryK_mixed(Tensor a, Tensor b, Tensor prec_idx, bool trans_a, bool trans_b, "
        "int[] mul_K, int[] mul_P, int[] mul_bias, bool mul_is_signed, "
        "bool accumulate_quant, int[] acc_K, int[] acc_P, int[] acc_bias, bool acc_is_signed, "
        "int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int mul_subnormals_mode, "
        "int acc_saturation_mode, int acc_subnormals_mode, "
        "int mul_prng_bits, int acc_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_superfp_mixed(Tensor a, Tensor b, Tensor prec_idx, bool trans_a, bool trans_b, "
        "int[] mul_man_bits, int[] mul_exp_bits, int[] mul_normal_binades, int[] mul_bias, bool mul_is_signed, "
        "bool accumulate_quant, int[] acc_man_bits, int[] acc_exp_bits, int[] acc_normal_binades, "
        "int[] acc_bias, bool acc_is_signed, "
        "int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int acc_saturation_mode, "
        "int mul_prng_bits, int acc_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_binaryK_fma_mixed(Tensor a, Tensor b, Tensor prec_idx, bool trans_a, bool trans_b, "
        "bool fma_quant, int[] fma_K, int[] fma_P, int[] fma_bias, bool fma_is_signed, "
        "int accumulate_algorithm, int round_mode, int fma_saturation_mode, "
        "int fma_subnormals_mode, int fma_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_superfp_fma_mixed(Tensor a, Tensor b, Tensor prec_idx, bool trans_a, bool trans_b, "
        "bool fma_quant, int[] fma_man_bits, int[] fma_exp_bits, int[] fma_normal_binades, "
        "int[] fma_bias, bool fma_is_signed, "
        "int accumulate_algorithm, int round_mode, int fma_saturation_mode, "
        "int fma_prng_bits) -> Tensor", seeded);
  // The conv ops (common/gemm_gather.h, common/gemm_conv_host.h): one pass
  // of a convolution, the forward pass or either gradient, as the GEMM of its
  // twin, with the operands gathered from the convolution's tensors. A
  // single-format conv op has its *_accumulated twin's schema, so it takes
  // every AccumulateAlgorithm, and a palette conv op its *_mixed twin's; in
  // both, the operand pair is followed by the geometry instead of the
  // transpose flags.
  m.def("custom_conv_binaryK(Tensor a, Tensor b, int conv_pass, int[] out_size, int[] stride, "
        "int[] padding, int[] dilation, int groups, int mul_K, int mul_P, int mul_bias, "
        "bool mul_is_signed, bool accumulate_quant, int acc_K, int acc_P, int acc_bias, "
        "bool acc_is_signed, int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int mul_subnormals_mode, int acc_saturation_mode, "
        "int acc_subnormals_mode, int mul_prng_bits, int acc_prng_bits, int block_size, "
        "bool outer_quant, int outer_K, int outer_P, int outer_bias, bool outer_is_signed, "
        "int outer_saturation_mode, int outer_subnormals_mode, int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_conv_binaryK_mixed(Tensor a, Tensor b, Tensor prec_idx, int conv_pass, "
        "int[] out_size, int[] stride, int[] padding, int[] dilation, int groups, "
        "int[] mul_K, int[] mul_P, int[] mul_bias, bool mul_is_signed, bool accumulate_quant, "
        "int[] acc_K, int[] acc_P, int[] acc_bias, bool acc_is_signed, "
        "int accumulate_algorithm, int round_mode, int mul_saturation_mode, "
        "int mul_subnormals_mode, int acc_saturation_mode, int acc_subnormals_mode, "
        "int mul_prng_bits, int acc_prng_bits) -> Tensor", seeded);
  m.def("custom_conv_binaryK_fma(Tensor a, Tensor b, int conv_pass, int[] out_size, "
        "int[] stride, int[] padding, int[] dilation, int groups, bool fma_quant, int fma_K, "
        "int fma_P, int fma_bias, bool fma_is_signed, int accumulate_algorithm, "
        "int round_mode, int fma_saturation_mode, int fma_subnormals_mode, int fma_prng_bits, "
        "int block_size, bool outer_quant, int outer_K, int outer_P, int outer_bias, "
        "bool outer_is_signed, int outer_saturation_mode, int outer_subnormals_mode, "
        "int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_conv_binaryK_fma_mixed(Tensor a, Tensor b, Tensor prec_idx, int conv_pass, "
        "int[] out_size, int[] stride, int[] padding, int[] dilation, int groups, "
        "bool fma_quant, int[] fma_K, int[] fma_P, int[] fma_bias, bool fma_is_signed, "
        "int accumulate_algorithm, int round_mode, int fma_saturation_mode, "
        "int fma_subnormals_mode, int fma_prng_bits) -> Tensor", seeded);
  m.def("custom_conv_superfp(Tensor a, Tensor b, int conv_pass, int[] out_size, int[] stride, "
        "int[] padding, int[] dilation, int groups, int mul_man_bits, int mul_exp_bits, "
        "int mul_normal_binades, int mul_bias, bool mul_is_signed, bool accumulate_quant, "
        "int acc_man_bits, int acc_exp_bits, int acc_normal_binades, int acc_bias, "
        "bool acc_is_signed, int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int acc_saturation_mode, int mul_prng_bits, "
        "int acc_prng_bits, int block_size, bool outer_quant, int outer_man_bits, "
        "int outer_exp_bits, int outer_normal_binades, int outer_bias, bool outer_is_signed, "
        "int outer_saturation_mode, int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_conv_superfp_mixed(Tensor a, Tensor b, Tensor prec_idx, int conv_pass, "
        "int[] out_size, int[] stride, int[] padding, int[] dilation, int groups, "
        "int[] mul_man_bits, int[] mul_exp_bits, int[] mul_normal_binades, int[] mul_bias, "
        "bool mul_is_signed, bool accumulate_quant, int[] acc_man_bits, int[] acc_exp_bits, "
        "int[] acc_normal_binades, int[] acc_bias, bool acc_is_signed, "
        "int accumulate_algorithm, int round_mode, int mul_saturation_mode, "
        "int acc_saturation_mode, int mul_prng_bits, int acc_prng_bits) -> Tensor", seeded);
  m.def("custom_conv_superfp_fma(Tensor a, Tensor b, int conv_pass, int[] out_size, "
        "int[] stride, int[] padding, int[] dilation, int groups, bool fma_quant, "
        "int fma_man_bits, int fma_exp_bits, int fma_normal_binades, int fma_bias, "
        "bool fma_is_signed, int accumulate_algorithm, int round_mode, "
        "int fma_saturation_mode, int fma_prng_bits, int block_size, bool outer_quant, "
        "int outer_man_bits, int outer_exp_bits, int outer_normal_binades, int outer_bias, "
        "bool outer_is_signed, int outer_saturation_mode, int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_conv_superfp_fma_mixed(Tensor a, Tensor b, Tensor prec_idx, int conv_pass, "
        "int[] out_size, int[] stride, int[] padding, int[] dilation, int groups, "
        "bool fma_quant, int[] fma_man_bits, int[] fma_exp_bits, int[] fma_normal_binades, "
        "int[] fma_bias, bool fma_is_signed, int accumulate_algorithm, int round_mode, "
        "int fma_saturation_mode, int fma_prng_bits) -> Tensor", seeded);
  // The block-format ops (common/block_decode.h; mptorch.number.BlockFormat).
  // `fmt` is the format's descriptor, an int list in BlockFmtField's order,
  // and the three floats are its largest element, its largest scale and its
  // per-tensor scale (1 for a format without one). block_pack writes uint8
  // codes and scales; block_unpack reads them back as `dtype`, where `cols`
  // is the unpadded length of the packed axis; block_quant does both at once,
  // with no packed intermediate. custom_matmul_block multiplies two packed
  // operands, A [M, K] and B [N, K] (or stored with K as their rows), in the
  // binaryK accumulate format given, under any AccumulateAlgorithm: its
  // accumulation arguments are the *_accumulated ops'. Its operands carry no
  // float dtype to choose a carrier by, so `binary64` chooses it: a float64
  // result computed in binary64, or a float32 one in binary32. Every block op
  // reads its format in that carrier.
  m.def("block_pack(Tensor x, int[] fmt, float elem_max, float scale_max, float tensor_scale, "
        "int round_mode) -> (Tensor, Tensor)", seeded);
  m.def("block_unpack(Tensor data, Tensor scales, int cols, int[] fmt, float elem_max, "
        "float scale_max, float tensor_scale, ScalarType dtype) -> Tensor", plain);
  m.def("block_quant(Tensor x, int[] fmt, float elem_max, float scale_max, float tensor_scale, "
        "int round_mode) -> Tensor", seeded);
  m.def("block_quant_(Tensor(a!) x, int[] fmt, float elem_max, float scale_max, "
        "float tensor_scale, int round_mode) -> ()", seeded);
  m.def("custom_matmul_block(Tensor a_data, Tensor a_scales, int a_cols, bool trans_a, "
        "Tensor b_data, Tensor b_scales, int b_cols, bool trans_b, "
        "int[] a_fmt, float a_elem_max, float a_scale_max, float a_tensor_scale, "
        "int[] b_fmt, float b_elem_max, float b_scale_max, float b_tensor_scale, "
        "bool fused, bool accumulate_quant, int acc_K, int acc_P, int acc_bias, bool acc_is_signed, "
        "int accumulate_algorithm, int round_mode, int acc_saturation_mode, "
        "int acc_subnormals_mode, int acc_prng_bits, "
        "int block_size, bool outer_quant, int outer_K, int outer_P, int outer_bias, "
        "bool outer_is_signed, int outer_saturation_mode, int outer_subnormals_mode, "
        "int outer_prng_bits, bool binary64=False) -> Tensor", seeded);
  // The cross-family ops (common/gemm_cross.h, common/gemm_cross_host.h): a
  // split mac whose products are rounded to a format of one family and whose
  // partial sums to a format of the other, named multiply family first. Each
  // takes the single-family split op's schema with the accumulate format in
  // its own family and no accumulate_quant: a sum left in the carrier has
  // only one family, and is that family's op. There is a NAIVE pair, its
  // *_accumulated twins, whose outer format is in the accumulate format's
  // family, and conv ops on the twins' schema.
  m.def("custom_matmul_binaryK_superfp(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "int mul_K, int mul_P, int mul_bias, bool mul_is_signed, int acc_man_bits, "
        "int acc_exp_bits, int acc_normal_binades, int acc_bias, bool acc_is_signed, "
        "int accumulate_algorithm, int round_mode, int mul_saturation_mode, "
        "int mul_subnormals_mode, int acc_saturation_mode, int mul_prng_bits, "
        "int acc_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_superfp_binaryK(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "int mul_man_bits, int mul_exp_bits, int mul_normal_binades, int mul_bias, "
        "bool mul_is_signed, int acc_K, int acc_P, int acc_bias, bool acc_is_signed, "
        "int accumulate_algorithm, int round_mode, int mul_saturation_mode, "
        "int acc_saturation_mode, int acc_subnormals_mode, int mul_prng_bits, "
        "int acc_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_binaryK_superfp_accumulated(Tensor a, Tensor b, bool trans_a, "
        "bool trans_b, int mul_K, int mul_P, int mul_bias, bool mul_is_signed, "
        "int acc_man_bits, int acc_exp_bits, int acc_normal_binades, int acc_bias, "
        "bool acc_is_signed, int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int mul_subnormals_mode, int acc_saturation_mode, "
        "int mul_prng_bits, int acc_prng_bits, int block_size, bool outer_quant, "
        "int outer_man_bits, int outer_exp_bits, int outer_normal_binades, int outer_bias, "
        "bool outer_is_signed, int outer_saturation_mode, int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_superfp_binaryK_accumulated(Tensor a, Tensor b, bool trans_a, "
        "bool trans_b, int mul_man_bits, int mul_exp_bits, int mul_normal_binades, "
        "int mul_bias, bool mul_is_signed, int acc_K, int acc_P, int acc_bias, "
        "bool acc_is_signed, int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int acc_saturation_mode, int acc_subnormals_mode, "
        "int mul_prng_bits, int acc_prng_bits, int block_size, bool outer_quant, int outer_K, "
        "int outer_P, int outer_bias, bool outer_is_signed, int outer_saturation_mode, "
        "int outer_subnormals_mode, int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_conv_binaryK_superfp(Tensor a, Tensor b, int conv_pass, int[] out_size, "
        "int[] stride, int[] padding, int[] dilation, int groups, int mul_K, int mul_P, "
        "int mul_bias, bool mul_is_signed, int acc_man_bits, int acc_exp_bits, "
        "int acc_normal_binades, int acc_bias, bool acc_is_signed, int accumulate_algorithm, "
        "int round_mode, int mul_saturation_mode, int mul_subnormals_mode, "
        "int acc_saturation_mode, int mul_prng_bits, int acc_prng_bits, int block_size, "
        "bool outer_quant, int outer_man_bits, int outer_exp_bits, int outer_normal_binades, "
        "int outer_bias, bool outer_is_signed, int outer_saturation_mode, "
        "int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_conv_superfp_binaryK(Tensor a, Tensor b, int conv_pass, int[] out_size, "
        "int[] stride, int[] padding, int[] dilation, int groups, int mul_man_bits, "
        "int mul_exp_bits, int mul_normal_binades, int mul_bias, bool mul_is_signed, "
        "int acc_K, int acc_P, int acc_bias, bool acc_is_signed, int accumulate_algorithm, "
        "int round_mode, int mul_saturation_mode, int acc_saturation_mode, "
        "int acc_subnormals_mode, int mul_prng_bits, int acc_prng_bits, int block_size, "
        "bool outer_quant, int outer_K, int outer_P, int outer_bias, bool outer_is_signed, "
        "int outer_saturation_mode, int outer_subnormals_mode, int outer_prng_bits) -> Tensor", seeded);

  // Round to odd (common/carrier_odd.h): the four NAIVE single-family GEMMs
  // with the mac's carrier steps rounded to odd, each on its twin's schema,
  // and, for the tests, the round-to-odd primitives themselves, elementwise
  // (op: 0 for fma(a, b, c), 1 for add(a, b), 2 for mul(a, b)).
  m.def("custom_matmul_binaryK_odd(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "int mul_K, int mul_P, int mul_bias, bool mul_is_signed, "
        "bool accumulate_quant, int acc_K, int acc_P, int acc_bias, bool acc_is_signed, "
        "int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int mul_subnormals_mode, "
        "int acc_saturation_mode, int acc_subnormals_mode, "
        "int mul_prng_bits, int acc_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_superfp_odd(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "int mul_man_bits, int mul_exp_bits, int mul_normal_binades, int mul_bias, bool mul_is_signed, "
        "bool accumulate_quant, int acc_man_bits, int acc_exp_bits, int acc_normal_binades, "
        "int acc_bias, bool acc_is_signed, "
        "int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int acc_saturation_mode, "
        "int mul_prng_bits, int acc_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_binaryK_fma_odd(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "bool fma_quant, int fma_K, int fma_P, int fma_bias, bool fma_is_signed, "
        "int accumulate_algorithm, int round_mode, int fma_saturation_mode, "
        "int fma_subnormals_mode, int fma_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_superfp_fma_odd(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "bool fma_quant, int fma_man_bits, int fma_exp_bits, int fma_normal_binades, "
        "int fma_bias, bool fma_is_signed, "
        "int accumulate_algorithm, int round_mode, int fma_saturation_mode, "
        "int fma_prng_bits) -> Tensor", seeded);
  m.def("_carrier_odd(Tensor a, Tensor b, Tensor c, int op) -> Tensor", plain);
  // _stochastic_cast (common/stochastic_cast.h), a test-only op: a format's
  // stochastic cast with each element's random word given as an input, so
  // that a test can count every draw. Since the draws are inputs, the op is
  // not nondeterministic_seeded.
  m.def("_stochastic_cast(Tensor x, Tensor draws, int family, int[] format, "
        "int stochastic_mode) -> Tensor", plain);
  // The other round-to-odd ops, each on its twin's schema: the palette and
  // cross-family GEMMs (common/carrier_odd_gemm_host.h) and the conv ops
  // (common/carrier_odd_conv_host.h). The GEMMs and the palette conv ops are
  // NAIVE only. The single-format and cross-family conv ops take the
  // *_accumulated tail, and run KAHAN, BLOCK and TREE in a build with
  // MPTORCH_ODD_ACCUMULATED=1.
  m.def("custom_matmul_binaryK_mixed_odd(Tensor a, Tensor b, Tensor prec_idx, bool trans_a, "
        "bool trans_b, int[] mul_K, int[] mul_P, int[] mul_bias, bool mul_is_signed, bool "
        "accumulate_quant, int[] acc_K, int[] acc_P, int[] acc_bias, bool acc_is_signed, int "
        "accumulate_algorithm, int round_mode, int mul_saturation_mode, int "
        "mul_subnormals_mode, int acc_saturation_mode, int acc_subnormals_mode, int "
        "mul_prng_bits, int acc_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_superfp_mixed_odd(Tensor a, Tensor b, Tensor prec_idx, bool trans_a, "
        "bool trans_b, int[] mul_man_bits, int[] mul_exp_bits, int[] mul_normal_binades, "
        "int[] mul_bias, bool mul_is_signed, bool accumulate_quant, int[] acc_man_bits, int[] "
        "acc_exp_bits, int[] acc_normal_binades, int[] acc_bias, bool acc_is_signed, int "
        "accumulate_algorithm, int round_mode, int mul_saturation_mode, int "
        "acc_saturation_mode, int mul_prng_bits, int acc_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_binaryK_fma_mixed_odd(Tensor a, Tensor b, Tensor prec_idx, bool "
        "trans_a, bool trans_b, bool fma_quant, int[] fma_K, int[] fma_P, int[] fma_bias, "
        "bool fma_is_signed, int accumulate_algorithm, int round_mode, int "
        "fma_saturation_mode, int fma_subnormals_mode, int fma_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_superfp_fma_mixed_odd(Tensor a, Tensor b, Tensor prec_idx, bool "
        "trans_a, bool trans_b, bool fma_quant, int[] fma_man_bits, int[] fma_exp_bits, int[] "
        "fma_normal_binades, int[] fma_bias, bool fma_is_signed, int accumulate_algorithm, "
        "int round_mode, int fma_saturation_mode, int fma_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_binaryK_superfp_odd(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "int mul_K, int mul_P, int mul_bias, bool mul_is_signed, int acc_man_bits, int "
        "acc_exp_bits, int acc_normal_binades, int acc_bias, bool acc_is_signed, int "
        "accumulate_algorithm, int round_mode, int mul_saturation_mode, int "
        "mul_subnormals_mode, int acc_saturation_mode, int mul_prng_bits, int acc_prng_bits) "
        "-> Tensor", seeded);
  m.def("custom_matmul_superfp_binaryK_odd(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "int mul_man_bits, int mul_exp_bits, int mul_normal_binades, int mul_bias, bool "
        "mul_is_signed, int acc_K, int acc_P, int acc_bias, bool acc_is_signed, int "
        "accumulate_algorithm, int round_mode, int mul_saturation_mode, int "
        "acc_saturation_mode, int acc_subnormals_mode, int mul_prng_bits, int acc_prng_bits) "
        "-> Tensor", seeded);
  m.def("custom_conv_binaryK_odd(Tensor a, Tensor b, int conv_pass, int[] out_size, int[] "
        "stride, int[] padding, int[] dilation, int groups, int mul_K, int mul_P, int "
        "mul_bias, bool mul_is_signed, bool accumulate_quant, int acc_K, int acc_P, int "
        "acc_bias, bool acc_is_signed, int accumulate_algorithm, int round_mode, int "
        "mul_saturation_mode, int mul_subnormals_mode, int acc_saturation_mode, int "
        "acc_subnormals_mode, int mul_prng_bits, int acc_prng_bits, int block_size, bool "
        "outer_quant, int outer_K, int outer_P, int outer_bias, bool outer_is_signed, int "
        "outer_saturation_mode, int outer_subnormals_mode, int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_conv_superfp_odd(Tensor a, Tensor b, int conv_pass, int[] out_size, int[] "
        "stride, int[] padding, int[] dilation, int groups, int mul_man_bits, int "
        "mul_exp_bits, int mul_normal_binades, int mul_bias, bool mul_is_signed, bool "
        "accumulate_quant, int acc_man_bits, int acc_exp_bits, int acc_normal_binades, int "
        "acc_bias, bool acc_is_signed, int accumulate_algorithm, int round_mode, int "
        "mul_saturation_mode, int acc_saturation_mode, int mul_prng_bits, int acc_prng_bits, "
        "int block_size, bool outer_quant, int outer_man_bits, int outer_exp_bits, int "
        "outer_normal_binades, int outer_bias, bool outer_is_signed, int "
        "outer_saturation_mode, int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_conv_binaryK_fma_odd(Tensor a, Tensor b, int conv_pass, int[] out_size, int[] "
        "stride, int[] padding, int[] dilation, int groups, bool fma_quant, int fma_K, int "
        "fma_P, int fma_bias, bool fma_is_signed, int accumulate_algorithm, int round_mode, "
        "int fma_saturation_mode, int fma_subnormals_mode, int fma_prng_bits, int block_size, "
        "bool outer_quant, int outer_K, int outer_P, int outer_bias, bool outer_is_signed, "
        "int outer_saturation_mode, int outer_subnormals_mode, int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_conv_superfp_fma_odd(Tensor a, Tensor b, int conv_pass, int[] out_size, int[] "
        "stride, int[] padding, int[] dilation, int groups, bool fma_quant, int fma_man_bits, "
        "int fma_exp_bits, int fma_normal_binades, int fma_bias, bool fma_is_signed, int "
        "accumulate_algorithm, int round_mode, int fma_saturation_mode, int fma_prng_bits, "
        "int block_size, bool outer_quant, int outer_man_bits, int outer_exp_bits, int "
        "outer_normal_binades, int outer_bias, bool outer_is_signed, int "
        "outer_saturation_mode, int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_conv_binaryK_mixed_odd(Tensor a, Tensor b, Tensor prec_idx, int conv_pass, "
        "int[] out_size, int[] stride, int[] padding, int[] dilation, int groups, int[] "
        "mul_K, int[] mul_P, int[] mul_bias, bool mul_is_signed, bool accumulate_quant, int[] "
        "acc_K, int[] acc_P, int[] acc_bias, bool acc_is_signed, int accumulate_algorithm, "
        "int round_mode, int mul_saturation_mode, int mul_subnormals_mode, int "
        "acc_saturation_mode, int acc_subnormals_mode, int mul_prng_bits, int acc_prng_bits) "
        "-> Tensor", seeded);
  m.def("custom_conv_superfp_mixed_odd(Tensor a, Tensor b, Tensor prec_idx, int conv_pass, "
        "int[] out_size, int[] stride, int[] padding, int[] dilation, int groups, int[] "
        "mul_man_bits, int[] mul_exp_bits, int[] mul_normal_binades, int[] mul_bias, bool "
        "mul_is_signed, bool accumulate_quant, int[] acc_man_bits, int[] acc_exp_bits, int[] "
        "acc_normal_binades, int[] acc_bias, bool acc_is_signed, int accumulate_algorithm, "
        "int round_mode, int mul_saturation_mode, int acc_saturation_mode, int mul_prng_bits, "
        "int acc_prng_bits) -> Tensor", seeded);
  m.def("custom_conv_binaryK_fma_mixed_odd(Tensor a, Tensor b, Tensor prec_idx, int "
        "conv_pass, int[] out_size, int[] stride, int[] padding, int[] dilation, int groups, "
        "bool fma_quant, int[] fma_K, int[] fma_P, int[] fma_bias, bool fma_is_signed, int "
        "accumulate_algorithm, int round_mode, int fma_saturation_mode, int "
        "fma_subnormals_mode, int fma_prng_bits) -> Tensor", seeded);
  m.def("custom_conv_superfp_fma_mixed_odd(Tensor a, Tensor b, Tensor prec_idx, int "
        "conv_pass, int[] out_size, int[] stride, int[] padding, int[] dilation, int groups, "
        "bool fma_quant, int[] fma_man_bits, int[] fma_exp_bits, int[] fma_normal_binades, "
        "int[] fma_bias, bool fma_is_signed, int accumulate_algorithm, int round_mode, int "
        "fma_saturation_mode, int fma_prng_bits) -> Tensor", seeded);
  m.def("custom_conv_binaryK_superfp_odd(Tensor a, Tensor b, int conv_pass, int[] out_size, "
        "int[] stride, int[] padding, int[] dilation, int groups, int mul_K, int mul_P, int "
        "mul_bias, bool mul_is_signed, int acc_man_bits, int acc_exp_bits, int "
        "acc_normal_binades, int acc_bias, bool acc_is_signed, int accumulate_algorithm, int "
        "round_mode, int mul_saturation_mode, int mul_subnormals_mode, int "
        "acc_saturation_mode, int mul_prng_bits, int acc_prng_bits, int block_size, bool "
        "outer_quant, int outer_man_bits, int outer_exp_bits, int outer_normal_binades, int "
        "outer_bias, bool outer_is_signed, int outer_saturation_mode, int outer_prng_bits) -> "
        "Tensor", seeded);
  m.def("custom_conv_superfp_binaryK_odd(Tensor a, Tensor b, int conv_pass, int[] out_size, "
        "int[] stride, int[] padding, int[] dilation, int groups, int mul_man_bits, int "
        "mul_exp_bits, int mul_normal_binades, int mul_bias, bool mul_is_signed, int acc_K, "
        "int acc_P, int acc_bias, bool acc_is_signed, int accumulate_algorithm, int "
        "round_mode, int mul_saturation_mode, int acc_saturation_mode, int "
        "acc_subnormals_mode, int mul_prng_bits, int acc_prng_bits, int block_size, bool "
        "outer_quant, int outer_K, int outer_P, int outer_bias, bool outer_is_signed, int "
        "outer_saturation_mode, int outer_subnormals_mode, int outer_prng_bits) -> Tensor", seeded);
  // Round to odd under KAHAN, BLOCK and TREE: the single-format and
  // cross-family GEMMs, each on its *_accumulated twin's schema
  // (common/carrier_odd_gemm_host.h). Only a build with
  // MPTORCH_ODD_ACCUMULATED=1 has their kernels; without it they raise,
  // naming the flag.
  m.def("custom_matmul_binaryK_accumulated_odd(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "int mul_K, int mul_P, int mul_bias, bool mul_is_signed, "
        "bool accumulate_quant, int acc_K, int acc_P, int acc_bias, bool acc_is_signed, "
        "int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int mul_subnormals_mode, "
        "int acc_saturation_mode, int acc_subnormals_mode, "
        "int mul_prng_bits, int acc_prng_bits, "
        "int block_size, bool outer_quant, int outer_K, int outer_P, int outer_bias, "
        "bool outer_is_signed, int outer_saturation_mode, int outer_subnormals_mode, "
        "int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_superfp_accumulated_odd(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "int mul_man_bits, int mul_exp_bits, int mul_normal_binades, int mul_bias, bool mul_is_signed, "
        "bool accumulate_quant, int acc_man_bits, int acc_exp_bits, int acc_normal_binades, "
        "int acc_bias, bool acc_is_signed, "
        "int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int acc_saturation_mode, "
        "int mul_prng_bits, int acc_prng_bits, "
        "int block_size, bool outer_quant, int outer_man_bits, int outer_exp_bits, "
        "int outer_normal_binades, int outer_bias, bool outer_is_signed, "
        "int outer_saturation_mode, int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_binaryK_fma_accumulated_odd(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "bool fma_quant, int fma_K, int fma_P, int fma_bias, bool fma_is_signed, "
        "int accumulate_algorithm, int round_mode, int fma_saturation_mode, "
        "int fma_subnormals_mode, int fma_prng_bits, "
        "int block_size, bool outer_quant, int outer_K, int outer_P, int outer_bias, "
        "bool outer_is_signed, int outer_saturation_mode, int outer_subnormals_mode, "
        "int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_superfp_fma_accumulated_odd(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "bool fma_quant, int fma_man_bits, int fma_exp_bits, int fma_normal_binades, "
        "int fma_bias, bool fma_is_signed, "
        "int accumulate_algorithm, int round_mode, int fma_saturation_mode, "
        "int fma_prng_bits, "
        "int block_size, bool outer_quant, int outer_man_bits, int outer_exp_bits, "
        "int outer_normal_binades, int outer_bias, bool outer_is_signed, "
        "int outer_saturation_mode, int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_binaryK_superfp_accumulated_odd(Tensor a, Tensor b, bool trans_a, "
        "bool trans_b, int mul_K, int mul_P, int mul_bias, bool mul_is_signed, "
        "int acc_man_bits, int acc_exp_bits, int acc_normal_binades, int acc_bias, "
        "bool acc_is_signed, int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int mul_subnormals_mode, int acc_saturation_mode, "
        "int mul_prng_bits, int acc_prng_bits, int block_size, bool outer_quant, "
        "int outer_man_bits, int outer_exp_bits, int outer_normal_binades, int outer_bias, "
        "bool outer_is_signed, int outer_saturation_mode, int outer_prng_bits) -> Tensor", seeded);
  m.def("custom_matmul_superfp_binaryK_accumulated_odd(Tensor a, Tensor b, bool trans_a, "
        "bool trans_b, int mul_man_bits, int mul_exp_bits, int mul_normal_binades, "
        "int mul_bias, bool mul_is_signed, int acc_K, int acc_P, int acc_bias, "
        "bool acc_is_signed, int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int acc_saturation_mode, int acc_subnormals_mode, "
        "int mul_prng_bits, int acc_prng_bits, int block_size, bool outer_quant, int outer_K, "
        "int outer_P, int outer_bias, bool outer_is_signed, int outer_saturation_mode, "
        "int outer_subnormals_mode, int outer_prng_bits) -> Tensor", seeded);
  // The scaled quantizers (common/scaled_quant_host.h): `a` a 2D tensor of
  // rows, `scale` its rows' scales in the carrier, block_size 0 for one
  // scale per row; each op then takes its elementwise twin's format
  // arguments.
  m.def("binaryK_quant_scaled(Tensor a, Tensor scale, int block_size, int K, int P, "
        "int bias, int prng_bits, bool is_signed, "
        "int round_mode, int saturation_mode, int subnormals_mode) -> Tensor", seeded);
  m.def("superfp_quant_scaled(Tensor a, Tensor scale, int block_size, int man_bits, int exp_bits, "
        "int normal_binades, int bias, int prng_bits, bool is_signed, "
        "int round_mode, int saturation_mode) -> Tensor", seeded);
  m.def("fixedpoint_quant_scaled(Tensor a, Tensor scale, int block_size, int wl, int fl, "
        "int prng_bits, bool is_signed, bool symmetric, "
        "int round_mode) -> Tensor", seeded);
  m.def("ocp_quant_scaled(Tensor a, Tensor scale, int block_size, int man_bits, int exp_bits, "
        "int bias, int reserved_codes, int prng_bits, int round_mode, int saturation_mode, "
        "bool preserve_neg_zero) -> Tensor", seeded);
  m.def("binaryK_quant_scaled_1pass(Tensor a, int block_size, float target, int margin, "
        "float eps, bool pow2, int K, int P, int bias, int prng_bits, bool is_signed, "
        "int round_mode, int saturation_mode, int subnormals_mode) -> Tensor", seeded);
  m.def("superfp_quant_scaled_1pass(Tensor a, int block_size, float target, int margin, "
        "float eps, bool pow2, int man_bits, int exp_bits, int normal_binades, int bias, "
        "int prng_bits, bool is_signed, int round_mode, int saturation_mode) -> Tensor", seeded);
  m.def("fixedpoint_quant_scaled_1pass(Tensor a, int block_size, float target, int margin, "
        "float eps, bool pow2, int wl, int fl, int prng_bits, bool is_signed, bool symmetric, "
        "int round_mode) -> Tensor", seeded);
  m.def("ocp_quant_scaled_1pass(Tensor a, int block_size, float target, int margin, "
        "float eps, bool pow2, int man_bits, int exp_bits, int bias, int reserved_codes, "
        "int prng_bits, int round_mode, int saturation_mode, bool preserve_neg_zero) -> Tensor",
        seeded);
  // P3109's BlockProject (common/block_project.h): x's element codes under
  // the scale codes given, shaped as block_pack writes its scales, in
  // block_pack's format arguments; the result is block_pack's data.
  m.def("block_project(Tensor x, Tensor scales, int[] fmt, float elem_max, float scale_max, "
        "float tensor_scale, int round_mode) -> Tensor", seeded);
  // The fixed-point GEMM (common/fixedpoint_gemm.h): a split mac (Q_M on the
  // carrier's product, then Q_A on the exact sum) or a fused one (Q_F on the
  // exact sum of the carrier's product and the running sum), NAIVE, each
  // rounding saturating or, with `wrap`, wrapping the accumulate format
  // around. The result is float64 when the accumulate format is wider than
  // the operands' dtype. `integer` runs the integer accumulator where the
  // carrier path would give the same bits (a test hook).
  m.def("custom_matmul_fixedpoint(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "int mul_wl, int mul_fl, bool mul_is_signed, bool mul_symmetric, "
        "int acc_wl, int acc_fl, bool acc_is_signed, bool acc_symmetric, "
        "int round_mode, int mul_prng_bits, int acc_prng_bits, bool wrap, "
        "bool integer=False) -> Tensor", seeded);
  m.def("custom_matmul_fixedpoint_fma(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "int fma_wl, int fma_fl, bool fma_is_signed, bool fma_symmetric, "
        "int round_mode, int fma_prng_bits, bool wrap) -> Tensor", seeded);
  // The fixed-point conv ops (common/fixedpoint_conv_host.h): one pass of a
  // convolution on the fixed-point GEMM's arithmetic, the GEMM op's format
  // arguments after the conv ops' geometry.
  m.def("custom_conv_fixedpoint(Tensor a, Tensor b, int conv_pass, int[] out_size, int[] stride, "
        "int[] padding, int[] dilation, int groups, "
        "int mul_wl, int mul_fl, bool mul_is_signed, bool mul_symmetric, "
        "int acc_wl, int acc_fl, bool acc_is_signed, bool acc_symmetric, "
        "int round_mode, int mul_prng_bits, int acc_prng_bits, bool wrap, "
        "bool integer=False) -> Tensor", seeded);
  m.def("custom_conv_fixedpoint_fma(Tensor a, Tensor b, int conv_pass, int[] out_size, int[] stride, "
        "int[] padding, int[] dilation, int groups, "
        "int fma_wl, int fma_fl, bool fma_is_signed, bool fma_symmetric, "
        "int round_mode, int fma_prng_bits, bool wrap) -> Tensor", seeded);
  // The fused pointwise ops (common/pointwise.h): op 0 to 6 is a + b, a - b,
  // a * b, a / b, sqrt(a), scalar - a or scalar / a, in the carrier, to
  // nearest or, with carrier_rounding RoundMode::RO, rounded to odd, then
  // the elementwise quantizer's cast; b broadcasts against a, and a number
  // operand is `scalar`. Each op then takes its elementwise twin's format
  // arguments.
  m.def("binaryK_pointwise(Tensor a, Tensor? b, float? scalar, int op, int carrier_rounding, "
        "int K, int P, int bias, int prng_bits, bool is_signed, "
        "int round_mode, int saturation_mode, int subnormals_mode) -> Tensor", seeded);
  m.def("superfp_pointwise(Tensor a, Tensor? b, float? scalar, int op, int carrier_rounding, "
        "int man_bits, int exp_bits, int normal_binades, int bias, int prng_bits, bool is_signed, "
        "int round_mode, int saturation_mode) -> Tensor", seeded);
  m.def("fixedpoint_pointwise(Tensor a, Tensor? b, float? scalar, int op, int carrier_rounding, "
        "int wl, int fl, int prng_bits, bool is_signed, bool symmetric, "
        "int round_mode) -> Tensor", seeded);
  m.def("ocp_pointwise(Tensor a, Tensor? b, float? scalar, int op, int carrier_rounding, "
        "int man_bits, int exp_bits, int bias, int reserved_codes, int prng_bits, "
        "int round_mode, int saturation_mode, bool preserve_neg_zero) -> Tensor", seeded);
  // The fused table ops (common/pointwise.h's PwlStep): a PWLTable at x in
  // the carrier, `entries` its values at the knots of [lo, hi] in x's
  // carrier, tails 0 (extend), 1 (clamp) or 2 (relu), and `rsqrt` for a
  // table of 1/sqrt over [1, 4) with its reduction; then the elementwise
  // quantizer's cast. Each op takes its elementwise twin's format arguments.
  m.def("binaryK_pwl(Tensor x, Tensor entries, float lo, float hi, int tails, bool rsqrt, "
        "int K, int P, int bias, int prng_bits, bool is_signed, "
        "int round_mode, int saturation_mode, int subnormals_mode) -> Tensor", seeded);
  m.def("superfp_pwl(Tensor x, Tensor entries, float lo, float hi, int tails, bool rsqrt, "
        "int man_bits, int exp_bits, int normal_binades, int bias, int prng_bits, bool is_signed, "
        "int round_mode, int saturation_mode) -> Tensor", seeded);
  m.def("fixedpoint_pwl(Tensor x, Tensor entries, float lo, float hi, int tails, bool rsqrt, "
        "int wl, int fl, int prng_bits, bool is_signed, bool symmetric, "
        "int round_mode) -> Tensor", seeded);
  m.def("ocp_pwl(Tensor x, Tensor entries, float lo, float hi, int tails, bool rsqrt, "
        "int man_bits, int exp_bits, int bias, int reserved_codes, int prng_bits, "
        "int round_mode, int saturation_mode, bool preserve_neg_zero) -> Tensor", seeded);
  // The counted GEMMs (common/gemm_counted.h): each *_accumulated op's
  // schema, under every algorithm, NAIVE included, returning the result
  // and an int64 [3, 6] tensor of its casts' numeric events (roles mul,
  // acc and outer by events casts, overflow, underflow, subnormal, inexact
  // and nan; common/event_counts.h). Their kernels are built with
  // MPTORCH_COUNTING=1; without it the ops raise, naming the flag.
  m.def("custom_matmul_binaryK_counted(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "int mul_K, int mul_P, int mul_bias, bool mul_is_signed, "
        "bool accumulate_quant, int acc_K, int acc_P, int acc_bias, bool acc_is_signed, "
        "int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int mul_subnormals_mode, "
        "int acc_saturation_mode, int acc_subnormals_mode, "
        "int mul_prng_bits, int acc_prng_bits, "
        "int block_size, bool outer_quant, int outer_K, int outer_P, int outer_bias, "
        "bool outer_is_signed, int outer_saturation_mode, int outer_subnormals_mode, "
        "int outer_prng_bits) -> (Tensor, Tensor)", seeded);
  m.def("custom_matmul_superfp_counted(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "int mul_man_bits, int mul_exp_bits, int mul_normal_binades, int mul_bias, bool mul_is_signed, "
        "bool accumulate_quant, int acc_man_bits, int acc_exp_bits, int acc_normal_binades, "
        "int acc_bias, bool acc_is_signed, "
        "int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int acc_saturation_mode, "
        "int mul_prng_bits, int acc_prng_bits, "
        "int block_size, bool outer_quant, int outer_man_bits, int outer_exp_bits, "
        "int outer_normal_binades, int outer_bias, bool outer_is_signed, "
        "int outer_saturation_mode, int outer_prng_bits) -> (Tensor, Tensor)", seeded);
  m.def("custom_matmul_binaryK_fma_counted(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "bool fma_quant, int fma_K, int fma_P, int fma_bias, bool fma_is_signed, "
        "int accumulate_algorithm, int round_mode, int fma_saturation_mode, "
        "int fma_subnormals_mode, int fma_prng_bits, "
        "int block_size, bool outer_quant, int outer_K, int outer_P, int outer_bias, "
        "bool outer_is_signed, int outer_saturation_mode, int outer_subnormals_mode, "
        "int outer_prng_bits) -> (Tensor, Tensor)", seeded);
  m.def("custom_matmul_superfp_fma_counted(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "bool fma_quant, int fma_man_bits, int fma_exp_bits, int fma_normal_binades, "
        "int fma_bias, bool fma_is_signed, "
        "int accumulate_algorithm, int round_mode, int fma_saturation_mode, "
        "int fma_prng_bits, "
        "int block_size, bool outer_quant, int outer_man_bits, int outer_exp_bits, "
        "int outer_normal_binades, int outer_bias, bool outer_is_signed, "
        "int outer_saturation_mode, int outer_prng_bits) -> (Tensor, Tensor)", seeded);
  // The counted conv ops: each single-format conv op's schema, returning the
  // result and its counts, as the counted GEMMs do.
  m.def("custom_conv_binaryK_counted(Tensor a, Tensor b, int conv_pass, int[] out_size, int[] stride, "
        "int[] padding, int[] dilation, int groups, int mul_K, int mul_P, int mul_bias, "
        "bool mul_is_signed, bool accumulate_quant, int acc_K, int acc_P, int acc_bias, "
        "bool acc_is_signed, int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int mul_subnormals_mode, int acc_saturation_mode, "
        "int acc_subnormals_mode, int mul_prng_bits, int acc_prng_bits, int block_size, "
        "bool outer_quant, int outer_K, int outer_P, int outer_bias, bool outer_is_signed, "
        "int outer_saturation_mode, int outer_subnormals_mode, int outer_prng_bits) -> (Tensor, Tensor)", seeded);
  m.def("custom_conv_binaryK_fma_counted(Tensor a, Tensor b, int conv_pass, int[] out_size, "
        "int[] stride, int[] padding, int[] dilation, int groups, bool fma_quant, int fma_K, "
        "int fma_P, int fma_bias, bool fma_is_signed, int accumulate_algorithm, "
        "int round_mode, int fma_saturation_mode, int fma_subnormals_mode, int fma_prng_bits, "
        "int block_size, bool outer_quant, int outer_K, int outer_P, int outer_bias, "
        "bool outer_is_signed, int outer_saturation_mode, int outer_subnormals_mode, "
        "int outer_prng_bits) -> (Tensor, Tensor)", seeded);
  m.def("custom_conv_superfp_counted(Tensor a, Tensor b, int conv_pass, int[] out_size, int[] stride, "
        "int[] padding, int[] dilation, int groups, int mul_man_bits, int mul_exp_bits, "
        "int mul_normal_binades, int mul_bias, bool mul_is_signed, bool accumulate_quant, "
        "int acc_man_bits, int acc_exp_bits, int acc_normal_binades, int acc_bias, "
        "bool acc_is_signed, int accumulate_algorithm, int round_mode, "
        "int mul_saturation_mode, int acc_saturation_mode, int mul_prng_bits, "
        "int acc_prng_bits, int block_size, bool outer_quant, int outer_man_bits, "
        "int outer_exp_bits, int outer_normal_binades, int outer_bias, bool outer_is_signed, "
        "int outer_saturation_mode, int outer_prng_bits) -> (Tensor, Tensor)", seeded);
  m.def("custom_conv_superfp_fma_counted(Tensor a, Tensor b, int conv_pass, int[] out_size, "
        "int[] stride, int[] padding, int[] dilation, int groups, bool fma_quant, "
        "int fma_man_bits, int fma_exp_bits, int fma_normal_binades, int fma_bias, "
        "bool fma_is_signed, int accumulate_algorithm, int round_mode, "
        "int fma_saturation_mode, int fma_prng_bits, int block_size, bool outer_quant, "
        "int outer_man_bits, int outer_exp_bits, int outer_normal_binades, int outer_bias, "
        "bool outer_is_signed, int outer_saturation_mode, int outer_prng_bits) -> (Tensor, Tensor)", seeded);
  // The counted fixed-point GEMM and conv ops, on their twins' schemas.
  m.def("custom_matmul_fixedpoint_counted(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "int mul_wl, int mul_fl, bool mul_is_signed, bool mul_symmetric, "
        "int acc_wl, int acc_fl, bool acc_is_signed, bool acc_symmetric, "
        "int round_mode, int mul_prng_bits, int acc_prng_bits, bool wrap, "
        "bool integer=False) -> (Tensor, Tensor)", seeded);
  m.def("custom_matmul_fixedpoint_fma_counted(Tensor a, Tensor b, bool trans_a, bool trans_b, "
        "int fma_wl, int fma_fl, bool fma_is_signed, bool fma_symmetric, "
        "int round_mode, int fma_prng_bits, bool wrap) -> (Tensor, Tensor)", seeded);
  m.def("custom_conv_fixedpoint_counted(Tensor a, Tensor b, int conv_pass, int[] out_size, int[] stride, "
        "int[] padding, int[] dilation, int groups, "
        "int mul_wl, int mul_fl, bool mul_is_signed, bool mul_symmetric, "
        "int acc_wl, int acc_fl, bool acc_is_signed, bool acc_symmetric, "
        "int round_mode, int mul_prng_bits, int acc_prng_bits, bool wrap, "
        "bool integer=False) -> (Tensor, Tensor)", seeded);
  m.def("custom_conv_fixedpoint_fma_counted(Tensor a, Tensor b, int conv_pass, int[] out_size, int[] stride, "
        "int[] padding, int[] dilation, int groups, "
        "int fma_wl, int fma_fl, bool fma_is_signed, bool fma_symmetric, "
        "int round_mode, int fma_prng_bits, bool wrap) -> (Tensor, Tensor)", seeded);
}
