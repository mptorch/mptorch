#pragma once

// The Meta kernels of every op, registered by meta_ops.cpp: the GEMM-shaped
// ones are defined in custom_*_entry.cpp, and the others across meta_ops.cpp,
// scaled_quant_meta.cpp, block_project_meta.cpp, and pointwise_meta.cpp. Each
// takes its op's schema, as the CPU, CUDA and MPS entry points declared in
// quant_ops.h do.

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <tuple>

using at::Tensor;

// Defined in meta_ops.cpp.
Tensor binaryK_quantize_meta(Tensor a, int64_t K, int64_t P, int64_t bias, int64_t prng_bits,
                             bool is_signed, int64_t round_mode, int64_t saturation_mode,
                             int64_t subnormals_mode);
void binaryK_quantize_meta_(Tensor &a, int64_t K, int64_t P, int64_t bias, int64_t prng_bits,
                            bool is_signed, int64_t round_mode, int64_t saturation_mode,
                            int64_t subnormals_mode);
Tensor superfp_quantize_meta(Tensor a, int64_t man_bits, int64_t exp_bits, int64_t normal_binades,
                             int64_t bias, int64_t prng_bits, bool is_signed, int64_t round_mode,
                             int64_t saturation_mode);
void superfp_quantize_meta_(Tensor &a, int64_t man_bits, int64_t exp_bits,
                            int64_t normal_binades, int64_t bias, int64_t prng_bits,
                            bool is_signed, int64_t round_mode, int64_t saturation_mode);
Tensor fixedpoint_quantize_meta(Tensor a, int64_t wl, int64_t fl, int64_t prng_bits,
                                bool is_signed, bool symmetric, int64_t round_mode);
void fixedpoint_quantize_meta_(Tensor &a, int64_t wl, int64_t fl, int64_t prng_bits,
                               bool is_signed, bool symmetric, int64_t round_mode);
Tensor ocp_quantize_meta(Tensor a, int64_t man_bits, int64_t exp_bits, int64_t bias,
                         int64_t reserved_codes, int64_t prng_bits, int64_t round_mode,
                         int64_t saturation_mode, bool preserve_neg_zero);
void ocp_quantize_meta_(Tensor &a, int64_t man_bits, int64_t exp_bits, int64_t bias,
                        int64_t reserved_codes, int64_t prng_bits, int64_t round_mode,
                        int64_t saturation_mode, bool preserve_neg_zero);
Tensor narrow_float64_meta(Tensor a, c10::ScalarType dtype);
Tensor compute_scale_meta(Tensor amax, double target, int64_t margin, double eps, bool pow2,
                          c10::ScalarType out_dtype);
std::tuple<Tensor, Tensor> block_pack_meta(Tensor x, c10::IntArrayRef fmt, double elem_max,
                                           double scale_max, double tensor_scale,
                                           int64_t round_mode);
Tensor block_unpack_meta(Tensor data, Tensor scales, int64_t cols, c10::IntArrayRef fmt,
                         double elem_max, double scale_max, double tensor_scale,
                         at::ScalarType dtype);
Tensor block_quantize_meta(Tensor x, c10::IntArrayRef fmt, double elem_max, double scale_max,
                           double tensor_scale, int64_t round_mode);
void block_quantize_meta_(Tensor &x, c10::IntArrayRef fmt, double elem_max, double scale_max,
                          double tensor_scale, int64_t round_mode);
Tensor carrier_odd_meta(Tensor a, Tensor b, Tensor c, int64_t op);
Tensor stochastic_cast_meta(Tensor x, Tensor draws, int64_t family, c10::IntArrayRef format,
                            int64_t stochastic_mode);

// Defined in custom_*_entry.cpp.
Tensor binaryK_matmul_meta(Tensor a, Tensor b, bool trans_a, bool trans_b,
                           int64_t mul_K, int64_t mul_P, int64_t mul_bias, bool mul_is_signed,
                           bool accumulate_quant, int64_t acc_K, int64_t acc_P,
                           int64_t acc_bias, bool acc_is_signed,
                           int64_t accumulate_algorithm, int64_t round_mode,
                           int64_t mul_saturation_mode, int64_t mul_subnormals_mode,
                           int64_t acc_saturation_mode, int64_t acc_subnormals_mode,
                           int64_t mul_prng_bits, int64_t acc_prng_bits);
Tensor binaryK_matmul_mixed_meta(Tensor a, Tensor b, Tensor prec_idx,
                                 bool trans_a, bool trans_b,
                                 c10::IntArrayRef mul_K, c10::IntArrayRef mul_P,
                                 c10::IntArrayRef mul_bias, bool mul_is_signed,
                                 bool accumulate_quant, c10::IntArrayRef acc_K,
                                 c10::IntArrayRef acc_P, c10::IntArrayRef acc_bias,
                                 bool acc_is_signed, int64_t accumulate_algorithm,
                                 int64_t round_mode, int64_t mul_saturation_mode,
                                 int64_t mul_subnormals_mode, int64_t acc_saturation_mode,
                                 int64_t acc_subnormals_mode, int64_t mul_prng_bits,
                                 int64_t acc_prng_bits);
Tensor binaryK_matmul_fma_meta(Tensor a, Tensor b, bool trans_a, bool trans_b,
                               bool fma_quant, int64_t fma_K, int64_t fma_P,
                               int64_t fma_bias, bool fma_is_signed,
                               int64_t accumulate_algorithm, int64_t round_mode,
                               int64_t fma_saturation_mode, int64_t fma_subnormals_mode,
                               int64_t fma_prng_bits);
Tensor binaryK_matmul_fma_mixed_meta(Tensor a, Tensor b, Tensor prec_idx,
                                     bool trans_a, bool trans_b, bool fma_quant,
                                     c10::IntArrayRef fma_K, c10::IntArrayRef fma_P,
                                     c10::IntArrayRef fma_bias, bool fma_is_signed,
                                     int64_t accumulate_algorithm, int64_t round_mode,
                                     int64_t fma_saturation_mode, int64_t fma_subnormals_mode,
                                     int64_t fma_prng_bits);
Tensor superfp_matmul_meta(Tensor a, Tensor b, bool trans_a, bool trans_b,
                           int64_t mul_man_bits, int64_t mul_exp_bits, int64_t mul_normal_binades,
                           int64_t mul_bias, bool mul_is_signed,
                           bool accumulate_quant, int64_t acc_man_bits, int64_t acc_exp_bits,
                           int64_t acc_normal_binades, int64_t acc_bias, bool acc_is_signed,
                           int64_t accumulate_algorithm, int64_t round_mode,
                           int64_t mul_saturation_mode, int64_t acc_saturation_mode,
                           int64_t mul_prng_bits, int64_t acc_prng_bits);
Tensor superfp_matmul_mixed_meta(Tensor a, Tensor b, Tensor prec_idx,
                                 bool trans_a, bool trans_b,
                                 c10::IntArrayRef mul_man_bits, c10::IntArrayRef mul_exp_bits,
                                 c10::IntArrayRef mul_normal_binades, c10::IntArrayRef mul_bias,
                                 bool mul_is_signed,
                                 bool accumulate_quant, c10::IntArrayRef acc_man_bits,
                                 c10::IntArrayRef acc_exp_bits,
                                 c10::IntArrayRef acc_normal_binades, c10::IntArrayRef acc_bias,
                                 bool acc_is_signed, int64_t accumulate_algorithm,
                                 int64_t round_mode, int64_t mul_saturation_mode,
                                 int64_t acc_saturation_mode, int64_t mul_prng_bits,
                                 int64_t acc_prng_bits);
Tensor superfp_matmul_fma_meta(Tensor a, Tensor b, bool trans_a, bool trans_b,
                               bool fma_quant, int64_t fma_man_bits, int64_t fma_exp_bits,
                               int64_t fma_normal_binades, int64_t fma_bias, bool fma_is_signed,
                               int64_t accumulate_algorithm, int64_t round_mode,
                               int64_t fma_saturation_mode, int64_t fma_prng_bits);
Tensor superfp_matmul_fma_mixed_meta(Tensor a, Tensor b, Tensor prec_idx,
                                     bool trans_a, bool trans_b, bool fma_quant,
                                     c10::IntArrayRef fma_man_bits, c10::IntArrayRef fma_exp_bits,
                                     c10::IntArrayRef fma_normal_binades,
                                     c10::IntArrayRef fma_bias, bool fma_is_signed,
                                     int64_t accumulate_algorithm, int64_t round_mode,
                                     int64_t fma_saturation_mode, int64_t fma_prng_bits);
Tensor binaryK_matmul_accumulated_meta(Tensor a, Tensor b, bool trans_a, bool trans_b,
                                       int64_t mul_K, int64_t mul_P, int64_t mul_bias, bool mul_is_signed,
                                       bool accumulate_quant, int64_t acc_K, int64_t acc_P,
                                       int64_t acc_bias, bool acc_is_signed,
                                       int64_t accumulate_algorithm, int64_t round_mode,
                                       int64_t mul_saturation_mode, int64_t mul_subnormals_mode,
                                       int64_t acc_saturation_mode, int64_t acc_subnormals_mode,
                                       int64_t mul_prng_bits, int64_t acc_prng_bits,
                                      int64_t block_size, bool outer_quant, int64_t outer_K, int64_t outer_P,
                                      int64_t outer_bias, bool outer_is_signed, int64_t outer_saturation_mode,
                                      int64_t outer_subnormals_mode, int64_t outer_prng_bits);
Tensor binaryK_matmul_fma_accumulated_meta(Tensor a, Tensor b, bool trans_a, bool trans_b,
                                           bool fma_quant, int64_t fma_K, int64_t fma_P,
                                           int64_t fma_bias, bool fma_is_signed,
                                           int64_t accumulate_algorithm, int64_t round_mode,
                                           int64_t fma_saturation_mode, int64_t fma_subnormals_mode,
                                           int64_t fma_prng_bits,
                                          int64_t block_size, bool outer_quant, int64_t outer_K, int64_t outer_P,
                                          int64_t outer_bias, bool outer_is_signed, int64_t outer_saturation_mode,
                                          int64_t outer_subnormals_mode, int64_t outer_prng_bits);
Tensor superfp_matmul_accumulated_meta(Tensor a, Tensor b, bool trans_a, bool trans_b,
                                       int64_t mul_man_bits, int64_t mul_exp_bits, int64_t mul_normal_binades,
                                       int64_t mul_bias, bool mul_is_signed,
                                       bool accumulate_quant, int64_t acc_man_bits, int64_t acc_exp_bits,
                                       int64_t acc_normal_binades, int64_t acc_bias, bool acc_is_signed,
                                       int64_t accumulate_algorithm, int64_t round_mode,
                                       int64_t mul_saturation_mode, int64_t acc_saturation_mode,
                                       int64_t mul_prng_bits, int64_t acc_prng_bits,
                                      int64_t block_size, bool outer_quant, int64_t outer_man_bits,
                                      int64_t outer_exp_bits, int64_t outer_normal_binades, int64_t outer_bias,
                                      bool outer_is_signed, int64_t outer_saturation_mode, int64_t outer_prng_bits);
Tensor superfp_matmul_fma_accumulated_meta(Tensor a, Tensor b, bool trans_a, bool trans_b,
                                           bool fma_quant, int64_t fma_man_bits, int64_t fma_exp_bits,
                                           int64_t fma_normal_binades, int64_t fma_bias, bool fma_is_signed,
                                           int64_t accumulate_algorithm, int64_t round_mode,
                                           int64_t fma_saturation_mode, int64_t fma_prng_bits,
                                          int64_t block_size, bool outer_quant, int64_t outer_man_bits,
                                          int64_t outer_exp_bits, int64_t outer_normal_binades, int64_t outer_bias,
                                          bool outer_is_signed, int64_t outer_saturation_mode, int64_t outer_prng_bits);
Tensor binaryK_superfp_matmul_meta(Tensor a, Tensor b, bool trans_a, bool trans_b,
                                  int64_t mul_K, int64_t mul_P, int64_t mul_bias, bool mul_is_signed,
                                  int64_t acc_man_bits, int64_t acc_exp_bits,
                                  int64_t acc_normal_binades, int64_t acc_bias, bool acc_is_signed,
                                  int64_t accumulate_algorithm, int64_t round_mode,
                                  int64_t mul_saturation_mode, int64_t mul_subnormals_mode,
                                  int64_t acc_saturation_mode, int64_t mul_prng_bits,
                                  int64_t acc_prng_bits);
Tensor superfp_binaryK_matmul_meta(Tensor a, Tensor b, bool trans_a, bool trans_b,
                                  int64_t mul_man_bits, int64_t mul_exp_bits,
                                  int64_t mul_normal_binades, int64_t mul_bias, bool mul_is_signed,
                                  int64_t acc_K, int64_t acc_P, int64_t acc_bias, bool acc_is_signed,
                                  int64_t accumulate_algorithm, int64_t round_mode,
                                  int64_t mul_saturation_mode, int64_t acc_saturation_mode,
                                  int64_t acc_subnormals_mode, int64_t mul_prng_bits,
                                  int64_t acc_prng_bits);
Tensor binaryK_superfp_matmul_accumulated_meta(
    Tensor a, Tensor b, bool trans_a, bool trans_b, int64_t mul_K, int64_t mul_P, int64_t mul_bias,
    bool mul_is_signed, int64_t acc_man_bits, int64_t acc_exp_bits, int64_t acc_normal_binades,
    int64_t acc_bias, bool acc_is_signed, int64_t accumulate_algorithm, int64_t round_mode,
    int64_t mul_saturation_mode, int64_t mul_subnormals_mode, int64_t acc_saturation_mode,
    int64_t mul_prng_bits, int64_t acc_prng_bits, int64_t block_size, bool outer_quant,
    int64_t outer_man_bits, int64_t outer_exp_bits, int64_t outer_normal_binades,
    int64_t outer_bias, bool outer_is_signed, int64_t outer_saturation_mode,
    int64_t outer_prng_bits);
Tensor superfp_binaryK_matmul_accumulated_meta(
    Tensor a, Tensor b, bool trans_a, bool trans_b, int64_t mul_man_bits, int64_t mul_exp_bits,
    int64_t mul_normal_binades, int64_t mul_bias, bool mul_is_signed, int64_t acc_K, int64_t acc_P,
    int64_t acc_bias, bool acc_is_signed, int64_t accumulate_algorithm, int64_t round_mode,
    int64_t mul_saturation_mode, int64_t acc_saturation_mode, int64_t acc_subnormals_mode,
    int64_t mul_prng_bits, int64_t acc_prng_bits, int64_t block_size, bool outer_quant,
    int64_t outer_K, int64_t outer_P, int64_t outer_bias, bool outer_is_signed,
    int64_t outer_saturation_mode, int64_t outer_subnormals_mode, int64_t outer_prng_bits);
Tensor binaryK_superfp_conv_meta(
    Tensor a, Tensor b, int64_t conv_pass, c10::IntArrayRef out_size, c10::IntArrayRef stride,
    c10::IntArrayRef padding, c10::IntArrayRef dilation, int64_t groups, int64_t mul_K,
    int64_t mul_P, int64_t mul_bias, bool mul_is_signed, int64_t acc_man_bits,
    int64_t acc_exp_bits, int64_t acc_normal_binades, int64_t acc_bias, bool acc_is_signed,
    int64_t accumulate_algorithm, int64_t round_mode, int64_t mul_saturation_mode,
    int64_t mul_subnormals_mode, int64_t acc_saturation_mode, int64_t mul_prng_bits,
    int64_t acc_prng_bits, int64_t block_size, bool outer_quant, int64_t outer_man_bits,
    int64_t outer_exp_bits, int64_t outer_normal_binades, int64_t outer_bias,
    bool outer_is_signed, int64_t outer_saturation_mode, int64_t outer_prng_bits);
Tensor superfp_binaryK_conv_meta(
    Tensor a, Tensor b, int64_t conv_pass, c10::IntArrayRef out_size, c10::IntArrayRef stride,
    c10::IntArrayRef padding, c10::IntArrayRef dilation, int64_t groups, int64_t mul_man_bits,
    int64_t mul_exp_bits, int64_t mul_normal_binades, int64_t mul_bias, bool mul_is_signed,
    int64_t acc_K, int64_t acc_P, int64_t acc_bias, bool acc_is_signed,
    int64_t accumulate_algorithm, int64_t round_mode, int64_t mul_saturation_mode,
    int64_t acc_saturation_mode, int64_t acc_subnormals_mode, int64_t mul_prng_bits,
    int64_t acc_prng_bits, int64_t block_size, bool outer_quant, int64_t outer_K,
    int64_t outer_P, int64_t outer_bias, bool outer_is_signed, int64_t outer_saturation_mode,
    int64_t outer_subnormals_mode, int64_t outer_prng_bits);
Tensor binaryK_conv_meta(Tensor a, Tensor b, int64_t conv_pass,
                        c10::IntArrayRef out_size, c10::IntArrayRef stride,
                        c10::IntArrayRef padding, c10::IntArrayRef dilation, int64_t groups,
                        int64_t mul_K, int64_t mul_P, int64_t mul_bias, bool mul_is_signed,
                        bool accumulate_quant, int64_t acc_K, int64_t acc_P, int64_t acc_bias,
                        bool acc_is_signed, int64_t accumulate_algorithm, int64_t round_mode,
                        int64_t mul_saturation_mode, int64_t mul_subnormals_mode,
                        int64_t acc_saturation_mode, int64_t acc_subnormals_mode,
                        int64_t mul_prng_bits, int64_t acc_prng_bits, int64_t block_size,
                        bool outer_quant, int64_t outer_K, int64_t outer_P, int64_t outer_bias,
                        bool outer_is_signed, int64_t outer_saturation_mode,
                        int64_t outer_subnormals_mode, int64_t outer_prng_bits);
Tensor binaryK_conv_mixed_meta(Tensor a, Tensor b, Tensor prec_idx,
                              int64_t conv_pass, c10::IntArrayRef out_size,
                              c10::IntArrayRef stride, c10::IntArrayRef padding,
                              c10::IntArrayRef dilation, int64_t groups, c10::IntArrayRef mul_K,
                              c10::IntArrayRef mul_P, c10::IntArrayRef mul_bias,
                              bool mul_is_signed, bool accumulate_quant, c10::IntArrayRef acc_K,
                              c10::IntArrayRef acc_P, c10::IntArrayRef acc_bias,
                              bool acc_is_signed, int64_t accumulate_algorithm,
                              int64_t round_mode, int64_t mul_saturation_mode,
                              int64_t mul_subnormals_mode, int64_t acc_saturation_mode,
                              int64_t acc_subnormals_mode, int64_t mul_prng_bits,
                              int64_t acc_prng_bits);
Tensor binaryK_conv_fma_meta(Tensor a, Tensor b, int64_t conv_pass,
                            c10::IntArrayRef out_size, c10::IntArrayRef stride,
                            c10::IntArrayRef padding, c10::IntArrayRef dilation, int64_t groups,
                            bool fma_quant, int64_t fma_K, int64_t fma_P, int64_t fma_bias,
                            bool fma_is_signed, int64_t accumulate_algorithm,
                            int64_t round_mode, int64_t fma_saturation_mode,
                            int64_t fma_subnormals_mode, int64_t fma_prng_bits,
                            int64_t block_size, bool outer_quant, int64_t outer_K,
                            int64_t outer_P, int64_t outer_bias, bool outer_is_signed,
                            int64_t outer_saturation_mode, int64_t outer_subnormals_mode,
                            int64_t outer_prng_bits);
Tensor binaryK_conv_fma_mixed_meta(Tensor a, Tensor b, Tensor prec_idx,
                                  int64_t conv_pass, c10::IntArrayRef out_size,
                                  c10::IntArrayRef stride, c10::IntArrayRef padding,
                                  c10::IntArrayRef dilation, int64_t groups, bool fma_quant,
                                  c10::IntArrayRef fma_K, c10::IntArrayRef fma_P,
                                  c10::IntArrayRef fma_bias, bool fma_is_signed,
                                  int64_t accumulate_algorithm, int64_t round_mode,
                                  int64_t fma_saturation_mode, int64_t fma_subnormals_mode,
                                  int64_t fma_prng_bits);
Tensor superfp_conv_meta(Tensor a, Tensor b, int64_t conv_pass,
                        c10::IntArrayRef out_size, c10::IntArrayRef stride,
                        c10::IntArrayRef padding, c10::IntArrayRef dilation, int64_t groups,
                        int64_t mul_man_bits, int64_t mul_exp_bits, int64_t mul_normal_binades,
                        int64_t mul_bias, bool mul_is_signed, bool accumulate_quant,
                        int64_t acc_man_bits, int64_t acc_exp_bits, int64_t acc_normal_binades,
                        int64_t acc_bias, bool acc_is_signed, int64_t accumulate_algorithm,
                        int64_t round_mode, int64_t mul_saturation_mode,
                        int64_t acc_saturation_mode, int64_t mul_prng_bits,
                        int64_t acc_prng_bits, int64_t block_size, bool outer_quant,
                        int64_t outer_man_bits, int64_t outer_exp_bits,
                        int64_t outer_normal_binades, int64_t outer_bias, bool outer_is_signed,
                        int64_t outer_saturation_mode, int64_t outer_prng_bits);
Tensor superfp_conv_mixed_meta(Tensor a, Tensor b, Tensor prec_idx,
                              int64_t conv_pass, c10::IntArrayRef out_size,
                              c10::IntArrayRef stride, c10::IntArrayRef padding,
                              c10::IntArrayRef dilation, int64_t groups,
                              c10::IntArrayRef mul_man_bits, c10::IntArrayRef mul_exp_bits,
                              c10::IntArrayRef mul_normal_binades, c10::IntArrayRef mul_bias,
                              bool mul_is_signed, bool accumulate_quant,
                              c10::IntArrayRef acc_man_bits, c10::IntArrayRef acc_exp_bits,
                              c10::IntArrayRef acc_normal_binades, c10::IntArrayRef acc_bias,
                              bool acc_is_signed, int64_t accumulate_algorithm,
                              int64_t round_mode, int64_t mul_saturation_mode,
                              int64_t acc_saturation_mode, int64_t mul_prng_bits,
                              int64_t acc_prng_bits);
Tensor superfp_conv_fma_meta(Tensor a, Tensor b, int64_t conv_pass,
                            c10::IntArrayRef out_size, c10::IntArrayRef stride,
                            c10::IntArrayRef padding, c10::IntArrayRef dilation, int64_t groups,
                            bool fma_quant, int64_t fma_man_bits, int64_t fma_exp_bits,
                            int64_t fma_normal_binades, int64_t fma_bias, bool fma_is_signed,
                            int64_t accumulate_algorithm, int64_t round_mode,
                            int64_t fma_saturation_mode, int64_t fma_prng_bits,
                            int64_t block_size, bool outer_quant, int64_t outer_man_bits,
                            int64_t outer_exp_bits, int64_t outer_normal_binades,
                            int64_t outer_bias, bool outer_is_signed,
                            int64_t outer_saturation_mode, int64_t outer_prng_bits);
Tensor superfp_conv_fma_mixed_meta(Tensor a, Tensor b, Tensor prec_idx,
                                  int64_t conv_pass, c10::IntArrayRef out_size,
                                  c10::IntArrayRef stride, c10::IntArrayRef padding,
                                  c10::IntArrayRef dilation, int64_t groups, bool fma_quant,
                                  c10::IntArrayRef fma_man_bits, c10::IntArrayRef fma_exp_bits,
                                  c10::IntArrayRef fma_normal_binades,
                                  c10::IntArrayRef fma_bias, bool fma_is_signed,
                                  int64_t accumulate_algorithm, int64_t round_mode,
                                  int64_t fma_saturation_mode, int64_t fma_prng_bits);
Tensor binaryK_matmul_odd_meta(Tensor a, Tensor b, bool trans_a, bool trans_b, int64_t mul_K,
                               int64_t mul_P, int64_t mul_bias, bool mul_is_signed,
                               bool accumulate_quant, int64_t acc_K, int64_t acc_P,
                               int64_t acc_bias, bool acc_is_signed, int64_t accumulate_algorithm,
                               int64_t round_mode, int64_t mul_saturation_mode,
                               int64_t mul_subnormals_mode, int64_t acc_saturation_mode,
                               int64_t acc_subnormals_mode, int64_t mul_prng_bits,
                               int64_t acc_prng_bits);
Tensor superfp_matmul_odd_meta(Tensor a, Tensor b, bool trans_a, bool trans_b,
                               int64_t mul_man_bits, int64_t mul_exp_bits,
                               int64_t mul_normal_binades, int64_t mul_bias, bool mul_is_signed,
                               bool accumulate_quant, int64_t acc_man_bits, int64_t acc_exp_bits,
                               int64_t acc_normal_binades, int64_t acc_bias, bool acc_is_signed,
                               int64_t accumulate_algorithm, int64_t round_mode,
                               int64_t mul_saturation_mode, int64_t acc_saturation_mode,
                               int64_t mul_prng_bits, int64_t acc_prng_bits);
Tensor binaryK_matmul_fma_odd_meta(Tensor a, Tensor b, bool trans_a, bool trans_b,
                                   bool fma_quant, int64_t fma_K, int64_t fma_P,
                                   int64_t fma_bias, bool fma_is_signed,
                                   int64_t accumulate_algorithm, int64_t round_mode,
                                   int64_t fma_saturation_mode, int64_t fma_subnormals_mode,
                                   int64_t fma_prng_bits);
Tensor superfp_matmul_fma_odd_meta(Tensor a, Tensor b, bool trans_a, bool trans_b,
                                   bool fma_quant, int64_t fma_man_bits, int64_t fma_exp_bits,
                                   int64_t fma_normal_binades, int64_t fma_bias,
                                   bool fma_is_signed, int64_t accumulate_algorithm,
                                   int64_t round_mode, int64_t fma_saturation_mode,
                                   int64_t fma_prng_bits);
Tensor block_matmul_meta(Tensor a_data, Tensor a_scales, int64_t a_cols, bool trans_a,
                         Tensor b_data, Tensor b_scales, int64_t b_cols, bool trans_b,
                         c10::IntArrayRef a_fmt, double a_elem_max, double a_scale_max,
                         double a_tensor_scale, c10::IntArrayRef b_fmt, double b_elem_max,
                         double b_scale_max, double b_tensor_scale, bool fused,
                         bool accumulate_quant, int64_t acc_K, int64_t acc_P, int64_t acc_bias,
                         bool acc_is_signed, int64_t accumulate_algorithm, int64_t round_mode,
                         int64_t acc_saturation_mode, int64_t acc_subnormals_mode,
                         int64_t acc_prng_bits, int64_t block_size, bool outer_quant,
                         int64_t outer_K, int64_t outer_P, int64_t outer_bias,
                         bool outer_is_signed, int64_t outer_saturation_mode,
                         int64_t outer_subnormals_mode, int64_t outer_prng_bits, bool binary64);

// The odd conv, cross-family and palette ops, defined in
// custom_matmul_odd_entry.cpp and custom_conv_odd_entry.cpp.
Tensor binaryK_matmul_mixed_odd_meta(Tensor a, Tensor b, Tensor prec_idx, bool trans_a,
                                     bool trans_b, c10::IntArrayRef mul_K, c10::IntArrayRef mul_P,
                                     c10::IntArrayRef mul_bias, bool mul_is_signed,
                                     bool accumulate_quant, c10::IntArrayRef acc_K,
                                     c10::IntArrayRef acc_P, c10::IntArrayRef acc_bias,
                                     bool acc_is_signed, int64_t accumulate_algorithm,
                                     int64_t round_mode, int64_t mul_saturation_mode,
                                     int64_t mul_subnormals_mode, int64_t acc_saturation_mode,
                                     int64_t acc_subnormals_mode, int64_t mul_prng_bits,
                                     int64_t acc_prng_bits);
Tensor superfp_matmul_mixed_odd_meta(Tensor a, Tensor b, Tensor prec_idx, bool trans_a,
                                     bool trans_b, c10::IntArrayRef mul_man_bits,
                                     c10::IntArrayRef mul_exp_bits,
                                     c10::IntArrayRef mul_normal_binades, c10::IntArrayRef mul_bias,
                                     bool mul_is_signed, bool accumulate_quant,
                                     c10::IntArrayRef acc_man_bits, c10::IntArrayRef acc_exp_bits,
                                     c10::IntArrayRef acc_normal_binades, c10::IntArrayRef acc_bias,
                                     bool acc_is_signed, int64_t accumulate_algorithm,
                                     int64_t round_mode, int64_t mul_saturation_mode,
                                     int64_t acc_saturation_mode, int64_t mul_prng_bits,
                                     int64_t acc_prng_bits);
Tensor binaryK_matmul_fma_mixed_odd_meta(Tensor a, Tensor b, Tensor prec_idx, bool trans_a,
                                         bool trans_b, bool fma_quant, c10::IntArrayRef fma_K,
                                         c10::IntArrayRef fma_P, c10::IntArrayRef fma_bias,
                                         bool fma_is_signed, int64_t accumulate_algorithm,
                                         int64_t round_mode, int64_t fma_saturation_mode,
                                         int64_t fma_subnormals_mode, int64_t fma_prng_bits);
Tensor superfp_matmul_fma_mixed_odd_meta(Tensor a, Tensor b, Tensor prec_idx, bool trans_a,
                                         bool trans_b, bool fma_quant,
                                         c10::IntArrayRef fma_man_bits,
                                         c10::IntArrayRef fma_exp_bits,
                                         c10::IntArrayRef fma_normal_binades,
                                         c10::IntArrayRef fma_bias, bool fma_is_signed,
                                         int64_t accumulate_algorithm, int64_t round_mode,
                                         int64_t fma_saturation_mode, int64_t fma_prng_bits);
Tensor binaryK_superfp_matmul_odd_meta(Tensor a, Tensor b, bool trans_a, bool trans_b,
                                       int64_t mul_K, int64_t mul_P, int64_t mul_bias,
                                       bool mul_is_signed, int64_t acc_man_bits,
                                       int64_t acc_exp_bits, int64_t acc_normal_binades,
                                       int64_t acc_bias, bool acc_is_signed,
                                       int64_t accumulate_algorithm, int64_t round_mode,
                                       int64_t mul_saturation_mode, int64_t mul_subnormals_mode,
                                       int64_t acc_saturation_mode, int64_t mul_prng_bits,
                                       int64_t acc_prng_bits);
Tensor superfp_binaryK_matmul_odd_meta(Tensor a, Tensor b, bool trans_a, bool trans_b,
                                       int64_t mul_man_bits, int64_t mul_exp_bits,
                                       int64_t mul_normal_binades, int64_t mul_bias,
                                       bool mul_is_signed, int64_t acc_K, int64_t acc_P,
                                       int64_t acc_bias, bool acc_is_signed,
                                       int64_t accumulate_algorithm, int64_t round_mode,
                                       int64_t mul_saturation_mode, int64_t acc_saturation_mode,
                                       int64_t acc_subnormals_mode, int64_t mul_prng_bits,
                                       int64_t acc_prng_bits);
Tensor binaryK_conv_odd_meta(Tensor a, Tensor b, int64_t conv_pass, c10::IntArrayRef out_size,
                             c10::IntArrayRef stride, c10::IntArrayRef padding,
                             c10::IntArrayRef dilation, int64_t groups, int64_t mul_K,
                             int64_t mul_P, int64_t mul_bias, bool mul_is_signed,
                             bool accumulate_quant, int64_t acc_K, int64_t acc_P, int64_t acc_bias,
                             bool acc_is_signed, int64_t accumulate_algorithm, int64_t round_mode,
                             int64_t mul_saturation_mode, int64_t mul_subnormals_mode,
                             int64_t acc_saturation_mode, int64_t acc_subnormals_mode,
                             int64_t mul_prng_bits, int64_t acc_prng_bits, int64_t block_size,
                             bool outer_quant, int64_t outer_K, int64_t outer_P, int64_t outer_bias,
                             bool outer_is_signed, int64_t outer_saturation_mode,
                             int64_t outer_subnormals_mode, int64_t outer_prng_bits);
Tensor superfp_conv_odd_meta(Tensor a, Tensor b, int64_t conv_pass, c10::IntArrayRef out_size,
                             c10::IntArrayRef stride, c10::IntArrayRef padding,
                             c10::IntArrayRef dilation, int64_t groups, int64_t mul_man_bits,
                             int64_t mul_exp_bits, int64_t mul_normal_binades, int64_t mul_bias,
                             bool mul_is_signed, bool accumulate_quant, int64_t acc_man_bits,
                             int64_t acc_exp_bits, int64_t acc_normal_binades, int64_t acc_bias,
                             bool acc_is_signed, int64_t accumulate_algorithm, int64_t round_mode,
                             int64_t mul_saturation_mode, int64_t acc_saturation_mode,
                             int64_t mul_prng_bits, int64_t acc_prng_bits, int64_t block_size,
                             bool outer_quant, int64_t outer_man_bits, int64_t outer_exp_bits,
                             int64_t outer_normal_binades, int64_t outer_bias, bool outer_is_signed,
                             int64_t outer_saturation_mode, int64_t outer_prng_bits);
Tensor binaryK_conv_fma_odd_meta(Tensor a, Tensor b, int64_t conv_pass, c10::IntArrayRef out_size,
                                 c10::IntArrayRef stride, c10::IntArrayRef padding,
                                 c10::IntArrayRef dilation, int64_t groups, bool fma_quant,
                                 int64_t fma_K, int64_t fma_P, int64_t fma_bias, bool fma_is_signed,
                                 int64_t accumulate_algorithm, int64_t round_mode,
                                 int64_t fma_saturation_mode, int64_t fma_subnormals_mode,
                                 int64_t fma_prng_bits, int64_t block_size, bool outer_quant,
                                 int64_t outer_K, int64_t outer_P, int64_t outer_bias,
                                 bool outer_is_signed, int64_t outer_saturation_mode,
                                 int64_t outer_subnormals_mode, int64_t outer_prng_bits);
Tensor superfp_conv_fma_odd_meta(Tensor a, Tensor b, int64_t conv_pass, c10::IntArrayRef out_size,
                                 c10::IntArrayRef stride, c10::IntArrayRef padding,
                                 c10::IntArrayRef dilation, int64_t groups, bool fma_quant,
                                 int64_t fma_man_bits, int64_t fma_exp_bits,
                                 int64_t fma_normal_binades, int64_t fma_bias, bool fma_is_signed,
                                 int64_t accumulate_algorithm, int64_t round_mode,
                                 int64_t fma_saturation_mode, int64_t fma_prng_bits,
                                 int64_t block_size, bool outer_quant, int64_t outer_man_bits,
                                 int64_t outer_exp_bits, int64_t outer_normal_binades,
                                 int64_t outer_bias, bool outer_is_signed,
                                 int64_t outer_saturation_mode, int64_t outer_prng_bits);
Tensor binaryK_conv_mixed_odd_meta(Tensor a, Tensor b, Tensor prec_idx, int64_t conv_pass,
                                   c10::IntArrayRef out_size, c10::IntArrayRef stride,
                                   c10::IntArrayRef padding, c10::IntArrayRef dilation,
                                   int64_t groups, c10::IntArrayRef mul_K, c10::IntArrayRef mul_P,
                                   c10::IntArrayRef mul_bias, bool mul_is_signed,
                                   bool accumulate_quant, c10::IntArrayRef acc_K,
                                   c10::IntArrayRef acc_P, c10::IntArrayRef acc_bias,
                                   bool acc_is_signed, int64_t accumulate_algorithm,
                                   int64_t round_mode, int64_t mul_saturation_mode,
                                   int64_t mul_subnormals_mode, int64_t acc_saturation_mode,
                                   int64_t acc_subnormals_mode, int64_t mul_prng_bits,
                                   int64_t acc_prng_bits);
Tensor superfp_conv_mixed_odd_meta(Tensor a, Tensor b, Tensor prec_idx, int64_t conv_pass,
                                   c10::IntArrayRef out_size, c10::IntArrayRef stride,
                                   c10::IntArrayRef padding, c10::IntArrayRef dilation,
                                   int64_t groups, c10::IntArrayRef mul_man_bits,
                                   c10::IntArrayRef mul_exp_bits,
                                   c10::IntArrayRef mul_normal_binades, c10::IntArrayRef mul_bias,
                                   bool mul_is_signed, bool accumulate_quant,
                                   c10::IntArrayRef acc_man_bits, c10::IntArrayRef acc_exp_bits,
                                   c10::IntArrayRef acc_normal_binades, c10::IntArrayRef acc_bias,
                                   bool acc_is_signed, int64_t accumulate_algorithm,
                                   int64_t round_mode, int64_t mul_saturation_mode,
                                   int64_t acc_saturation_mode, int64_t mul_prng_bits,
                                   int64_t acc_prng_bits);
Tensor binaryK_conv_fma_mixed_odd_meta(Tensor a, Tensor b, Tensor prec_idx, int64_t conv_pass,
                                       c10::IntArrayRef out_size, c10::IntArrayRef stride,
                                       c10::IntArrayRef padding, c10::IntArrayRef dilation,
                                       int64_t groups, bool fma_quant, c10::IntArrayRef fma_K,
                                       c10::IntArrayRef fma_P, c10::IntArrayRef fma_bias,
                                       bool fma_is_signed, int64_t accumulate_algorithm,
                                       int64_t round_mode, int64_t fma_saturation_mode,
                                       int64_t fma_subnormals_mode, int64_t fma_prng_bits);
Tensor superfp_conv_fma_mixed_odd_meta(Tensor a, Tensor b, Tensor prec_idx, int64_t conv_pass,
                                       c10::IntArrayRef out_size, c10::IntArrayRef stride,
                                       c10::IntArrayRef padding, c10::IntArrayRef dilation,
                                       int64_t groups, bool fma_quant,
                                       c10::IntArrayRef fma_man_bits, c10::IntArrayRef fma_exp_bits,
                                       c10::IntArrayRef fma_normal_binades,
                                       c10::IntArrayRef fma_bias, bool fma_is_signed,
                                       int64_t accumulate_algorithm, int64_t round_mode,
                                       int64_t fma_saturation_mode, int64_t fma_prng_bits);
Tensor binaryK_superfp_conv_odd_meta(Tensor a, Tensor b, int64_t conv_pass,
                                     c10::IntArrayRef out_size, c10::IntArrayRef stride,
                                     c10::IntArrayRef padding, c10::IntArrayRef dilation,
                                     int64_t groups, int64_t mul_K, int64_t mul_P, int64_t mul_bias,
                                     bool mul_is_signed, int64_t acc_man_bits, int64_t acc_exp_bits,
                                     int64_t acc_normal_binades, int64_t acc_bias,
                                     bool acc_is_signed, int64_t accumulate_algorithm,
                                     int64_t round_mode, int64_t mul_saturation_mode,
                                     int64_t mul_subnormals_mode, int64_t acc_saturation_mode,
                                     int64_t mul_prng_bits, int64_t acc_prng_bits,
                                     int64_t block_size, bool outer_quant, int64_t outer_man_bits,
                                     int64_t outer_exp_bits, int64_t outer_normal_binades,
                                     int64_t outer_bias, bool outer_is_signed,
                                     int64_t outer_saturation_mode, int64_t outer_prng_bits);
Tensor superfp_binaryK_conv_odd_meta(Tensor a, Tensor b, int64_t conv_pass,
                                     c10::IntArrayRef out_size, c10::IntArrayRef stride,
                                     c10::IntArrayRef padding, c10::IntArrayRef dilation,
                                     int64_t groups, int64_t mul_man_bits, int64_t mul_exp_bits,
                                     int64_t mul_normal_binades, int64_t mul_bias,
                                     bool mul_is_signed, int64_t acc_K, int64_t acc_P,
                                     int64_t acc_bias, bool acc_is_signed,
                                     int64_t accumulate_algorithm, int64_t round_mode,
                                     int64_t mul_saturation_mode, int64_t acc_saturation_mode,
                                     int64_t acc_subnormals_mode, int64_t mul_prng_bits,
                                     int64_t acc_prng_bits, int64_t block_size, bool outer_quant,
                                     int64_t outer_K, int64_t outer_P, int64_t outer_bias,
                                     bool outer_is_signed, int64_t outer_saturation_mode,
                                     int64_t outer_subnormals_mode, int64_t outer_prng_bits);

// The *_accumulated_odd ops, copies of the bodies in
// common/carrier_odd_gemm_host.h (custom_matmul_odd_entry.cpp).
Tensor binaryK_matmul_accumulated_odd_meta(Tensor a, Tensor b, bool trans_a, bool trans_b, int64_t mul_K, int64_t mul_P, int64_t mul_bias, bool mul_is_signed, bool accumulate_quant, int64_t acc_K, int64_t acc_P, int64_t acc_bias, bool acc_is_signed, int64_t accumulate_algorithm, int64_t round_mode, int64_t mul_saturation_mode, int64_t mul_subnormals_mode, int64_t acc_saturation_mode, int64_t acc_subnormals_mode, int64_t mul_prng_bits, int64_t acc_prng_bits, int64_t block_size, bool outer_quant, int64_t outer_K, int64_t outer_P, int64_t outer_bias, bool outer_is_signed, int64_t outer_saturation_mode, int64_t outer_subnormals_mode, int64_t outer_prng_bits);
Tensor superfp_matmul_accumulated_odd_meta(Tensor a, Tensor b, bool trans_a, bool trans_b, int64_t mul_man_bits, int64_t mul_exp_bits, int64_t mul_normal_binades, int64_t mul_bias, bool mul_is_signed, bool accumulate_quant, int64_t acc_man_bits, int64_t acc_exp_bits, int64_t acc_normal_binades, int64_t acc_bias, bool acc_is_signed, int64_t accumulate_algorithm, int64_t round_mode, int64_t mul_saturation_mode, int64_t acc_saturation_mode, int64_t mul_prng_bits, int64_t acc_prng_bits, int64_t block_size, bool outer_quant, int64_t outer_man_bits, int64_t outer_exp_bits, int64_t outer_normal_binades, int64_t outer_bias, bool outer_is_signed, int64_t outer_saturation_mode, int64_t outer_prng_bits);
Tensor binaryK_matmul_fma_accumulated_odd_meta(Tensor a, Tensor b, bool trans_a, bool trans_b, bool fma_quant, int64_t fma_K, int64_t fma_P, int64_t fma_bias, bool fma_is_signed, int64_t accumulate_algorithm, int64_t round_mode, int64_t fma_saturation_mode, int64_t fma_subnormals_mode, int64_t fma_prng_bits, int64_t block_size, bool outer_quant, int64_t outer_K, int64_t outer_P, int64_t outer_bias, bool outer_is_signed, int64_t outer_saturation_mode, int64_t outer_subnormals_mode, int64_t outer_prng_bits);
Tensor superfp_matmul_fma_accumulated_odd_meta(Tensor a, Tensor b, bool trans_a, bool trans_b, bool fma_quant, int64_t fma_man_bits, int64_t fma_exp_bits, int64_t fma_normal_binades, int64_t fma_bias, bool fma_is_signed, int64_t accumulate_algorithm, int64_t round_mode, int64_t fma_saturation_mode, int64_t fma_prng_bits, int64_t block_size, bool outer_quant, int64_t outer_man_bits, int64_t outer_exp_bits, int64_t outer_normal_binades, int64_t outer_bias, bool outer_is_signed, int64_t outer_saturation_mode, int64_t outer_prng_bits);
Tensor binaryK_superfp_matmul_accumulated_odd_meta(Tensor a, Tensor b, bool trans_a, bool trans_b, int64_t mul_K, int64_t mul_P, int64_t mul_bias, bool mul_is_signed, int64_t acc_man_bits, int64_t acc_exp_bits, int64_t acc_normal_binades, int64_t acc_bias, bool acc_is_signed, int64_t accumulate_algorithm, int64_t round_mode, int64_t mul_saturation_mode, int64_t mul_subnormals_mode, int64_t acc_saturation_mode, int64_t mul_prng_bits, int64_t acc_prng_bits, int64_t block_size, bool outer_quant, int64_t outer_man_bits, int64_t outer_exp_bits, int64_t outer_normal_binades, int64_t outer_bias, bool outer_is_signed, int64_t outer_saturation_mode, int64_t outer_prng_bits);
Tensor superfp_binaryK_matmul_accumulated_odd_meta(Tensor a, Tensor b, bool trans_a, bool trans_b, int64_t mul_man_bits, int64_t mul_exp_bits, int64_t mul_normal_binades, int64_t mul_bias, bool mul_is_signed, int64_t acc_K, int64_t acc_P, int64_t acc_bias, bool acc_is_signed, int64_t accumulate_algorithm, int64_t round_mode, int64_t mul_saturation_mode, int64_t acc_saturation_mode, int64_t acc_subnormals_mode, int64_t mul_prng_bits, int64_t acc_prng_bits, int64_t block_size, bool outer_quant, int64_t outer_K, int64_t outer_P, int64_t outer_bias, bool outer_is_signed, int64_t outer_saturation_mode, int64_t outer_subnormals_mode, int64_t outer_prng_bits);

// Defined in scaled_quant_meta.cpp: the scaled quantizers (common/scaled_quant_host.h).
Tensor binaryK_quantize_scaled_meta(Tensor a, Tensor scale, int64_t block_size, int64_t K, int64_t P, int64_t bias, int64_t prng_bits, bool is_signed, int64_t round_mode, int64_t saturation_mode, int64_t subnormals_mode);
Tensor superfp_quantize_scaled_meta(Tensor a, Tensor scale, int64_t block_size, int64_t man_bits, int64_t exp_bits, int64_t normal_binades, int64_t bias, int64_t prng_bits, bool is_signed, int64_t round_mode, int64_t saturation_mode);
Tensor fixedpoint_quantize_scaled_meta(Tensor a, Tensor scale, int64_t block_size, int64_t wl, int64_t fl, int64_t prng_bits, bool is_signed, bool symmetric, int64_t round_mode);
Tensor ocp_quantize_scaled_meta(Tensor a, Tensor scale, int64_t block_size, int64_t man_bits, int64_t exp_bits, int64_t bias, int64_t reserved_codes, int64_t prng_bits, int64_t round_mode, int64_t saturation_mode, bool preserve_neg_zero);
Tensor binaryK_quantize_scaled_1pass_meta(Tensor a, int64_t block_size, double target, int64_t margin, double eps, bool pow2, int64_t K, int64_t P, int64_t bias, int64_t prng_bits, bool is_signed, int64_t round_mode, int64_t saturation_mode, int64_t subnormals_mode);
Tensor superfp_quantize_scaled_1pass_meta(Tensor a, int64_t block_size, double target, int64_t margin, double eps, bool pow2, int64_t man_bits, int64_t exp_bits, int64_t normal_binades, int64_t bias, int64_t prng_bits, bool is_signed, int64_t round_mode, int64_t saturation_mode);
Tensor fixedpoint_quantize_scaled_1pass_meta(Tensor a, int64_t block_size, double target, int64_t margin, double eps, bool pow2, int64_t wl, int64_t fl, int64_t prng_bits, bool is_signed, bool symmetric, int64_t round_mode);
Tensor ocp_quantize_scaled_1pass_meta(Tensor a, int64_t block_size, double target, int64_t margin, double eps, bool pow2, int64_t man_bits, int64_t exp_bits, int64_t bias, int64_t reserved_codes, int64_t prng_bits, int64_t round_mode, int64_t saturation_mode, bool preserve_neg_zero);

// Defined in block_project_meta.cpp: P3109's BlockProject (common/block_project.h).
Tensor block_project_meta(Tensor x, Tensor scales, c10::IntArrayRef fmt, double elem_max, double scale_max, double tensor_scale, int64_t round_mode);

// Defined in custom_matmul_fixedpoint_entry.cpp: the fixed-point GEMM (common/fixedpoint_gemm.h).
Tensor fixedpoint_matmul_meta(Tensor a, Tensor b, bool trans_a, bool trans_b, int64_t mul_wl, int64_t mul_fl, bool mul_is_signed, bool mul_symmetric, int64_t acc_wl, int64_t acc_fl, bool acc_is_signed, bool acc_symmetric, int64_t round_mode, int64_t mul_prng_bits, int64_t acc_prng_bits, bool wrap, bool integer);
Tensor fixedpoint_matmul_fma_meta(Tensor a, Tensor b, bool trans_a, bool trans_b, int64_t fma_wl, int64_t fma_fl, bool fma_is_signed, bool fma_symmetric, int64_t round_mode, int64_t fma_prng_bits, bool wrap);

// Defined in custom_conv_fixedpoint_entry.cpp: the fixed-point conv ops
// (common/fixedpoint_conv_host.h).
Tensor fixedpoint_conv_meta(Tensor a, Tensor b, int64_t conv_pass, c10::IntArrayRef out_size, c10::IntArrayRef stride, c10::IntArrayRef padding, c10::IntArrayRef dilation, int64_t groups, int64_t mul_wl, int64_t mul_fl, bool mul_is_signed, bool mul_symmetric, int64_t acc_wl, int64_t acc_fl, bool acc_is_signed, bool acc_symmetric, int64_t round_mode, int64_t mul_prng_bits, int64_t acc_prng_bits, bool wrap, bool integer);
Tensor fixedpoint_conv_fma_meta(Tensor a, Tensor b, int64_t conv_pass, c10::IntArrayRef out_size, c10::IntArrayRef stride, c10::IntArrayRef padding, c10::IntArrayRef dilation, int64_t groups, int64_t fma_wl, int64_t fma_fl, bool fma_is_signed, bool fma_symmetric, int64_t round_mode, int64_t fma_prng_bits, bool wrap);

// Defined in pointwise_meta.cpp: the fused pointwise and table ops (common/pointwise.h).
Tensor binaryK_pointwise_meta(Tensor a, std::optional<Tensor> b, std::optional<double> scalar, int64_t op, int64_t carrier_rounding, int64_t K, int64_t P, int64_t bias, int64_t prng_bits, bool is_signed, int64_t round_mode, int64_t saturation_mode, int64_t subnormals_mode);
Tensor superfp_pointwise_meta(Tensor a, std::optional<Tensor> b, std::optional<double> scalar, int64_t op, int64_t carrier_rounding, int64_t man_bits, int64_t exp_bits, int64_t normal_binades, int64_t bias, int64_t prng_bits, bool is_signed, int64_t round_mode, int64_t saturation_mode);
Tensor fixedpoint_pointwise_meta(Tensor a, std::optional<Tensor> b, std::optional<double> scalar, int64_t op, int64_t carrier_rounding, int64_t wl, int64_t fl, int64_t prng_bits, bool is_signed, bool symmetric, int64_t round_mode);
Tensor binaryK_pwl_meta(Tensor x, Tensor entries, double lo, double hi, int64_t tails, bool rsqrt, int64_t K, int64_t P, int64_t bias, int64_t prng_bits, bool is_signed, int64_t round_mode, int64_t saturation_mode, int64_t subnormals_mode);
Tensor superfp_pwl_meta(Tensor x, Tensor entries, double lo, double hi, int64_t tails, bool rsqrt, int64_t man_bits, int64_t exp_bits, int64_t normal_binades, int64_t bias, int64_t prng_bits, bool is_signed, int64_t round_mode, int64_t saturation_mode);
Tensor fixedpoint_pwl_meta(Tensor x, Tensor entries, double lo, double hi, int64_t tails, bool rsqrt, int64_t wl, int64_t fl, int64_t prng_bits, bool is_signed, bool symmetric, int64_t round_mode);
Tensor ocp_pointwise_meta(Tensor a, std::optional<Tensor> b, std::optional<double> scalar, int64_t op, int64_t carrier_rounding, int64_t man_bits, int64_t exp_bits, int64_t bias, int64_t reserved_codes, int64_t prng_bits, int64_t round_mode, int64_t saturation_mode, bool preserve_neg_zero);
Tensor ocp_pwl_meta(Tensor x, Tensor entries, double lo, double hi, int64_t tails, bool rsqrt, int64_t man_bits, int64_t exp_bits, int64_t bias, int64_t reserved_codes, int64_t prng_bits, int64_t round_mode, int64_t saturation_mode, bool preserve_neg_zero);

// Defined in custom_matmul_counted_entry.cpp: the counted GEMM ops (common/gemm_counted.h).
std::tuple<Tensor, Tensor> binaryK_matmul_counted_meta(Tensor a, Tensor b, bool trans_a, bool trans_b, int64_t mul_K, int64_t mul_P, int64_t mul_bias, bool mul_is_signed, bool accumulate_quant, int64_t acc_K, int64_t acc_P, int64_t acc_bias, bool acc_is_signed, int64_t accumulate_algorithm, int64_t round_mode, int64_t mul_saturation_mode, int64_t mul_subnormals_mode, int64_t acc_saturation_mode, int64_t acc_subnormals_mode, int64_t mul_prng_bits, int64_t acc_prng_bits, int64_t block_size, bool outer_quant, int64_t outer_K, int64_t outer_P, int64_t outer_bias, bool outer_is_signed, int64_t outer_saturation_mode, int64_t outer_subnormals_mode, int64_t outer_prng_bits);
std::tuple<Tensor, Tensor> superfp_matmul_counted_meta(Tensor a, Tensor b, bool trans_a, bool trans_b, int64_t mul_man_bits, int64_t mul_exp_bits, int64_t mul_normal_binades, int64_t mul_bias, bool mul_is_signed, bool accumulate_quant, int64_t acc_man_bits, int64_t acc_exp_bits, int64_t acc_normal_binades, int64_t acc_bias, bool acc_is_signed, int64_t accumulate_algorithm, int64_t round_mode, int64_t mul_saturation_mode, int64_t acc_saturation_mode, int64_t mul_prng_bits, int64_t acc_prng_bits, int64_t block_size, bool outer_quant, int64_t outer_man_bits, int64_t outer_exp_bits, int64_t outer_normal_binades, int64_t outer_bias, bool outer_is_signed, int64_t outer_saturation_mode, int64_t outer_prng_bits);
std::tuple<Tensor, Tensor> binaryK_matmul_fma_counted_meta(Tensor a, Tensor b, bool trans_a, bool trans_b, bool fma_quant, int64_t fma_K, int64_t fma_P, int64_t fma_bias, bool fma_is_signed, int64_t accumulate_algorithm, int64_t round_mode, int64_t fma_saturation_mode, int64_t fma_subnormals_mode, int64_t fma_prng_bits, int64_t block_size, bool outer_quant, int64_t outer_K, int64_t outer_P, int64_t outer_bias, bool outer_is_signed, int64_t outer_saturation_mode, int64_t outer_subnormals_mode, int64_t outer_prng_bits);
std::tuple<Tensor, Tensor> superfp_matmul_fma_counted_meta(Tensor a, Tensor b, bool trans_a, bool trans_b, bool fma_quant, int64_t fma_man_bits, int64_t fma_exp_bits, int64_t fma_normal_binades, int64_t fma_bias, bool fma_is_signed, int64_t accumulate_algorithm, int64_t round_mode, int64_t fma_saturation_mode, int64_t fma_prng_bits, int64_t block_size, bool outer_quant, int64_t outer_man_bits, int64_t outer_exp_bits, int64_t outer_normal_binades, int64_t outer_bias, bool outer_is_signed, int64_t outer_saturation_mode, int64_t outer_prng_bits);

// Defined in custom_conv_counted_entry.cpp: the counted conv ops (common/gemm_counted.h).
std::tuple<Tensor, Tensor> binaryK_conv_counted_meta(Tensor a, Tensor b, int64_t conv_pass, c10::IntArrayRef out_size, c10::IntArrayRef stride, c10::IntArrayRef padding, c10::IntArrayRef dilation, int64_t groups, int64_t mul_K, int64_t mul_P, int64_t mul_bias, bool mul_is_signed, bool accumulate_quant, int64_t acc_K, int64_t acc_P, int64_t acc_bias, bool acc_is_signed, int64_t accumulate_algorithm, int64_t round_mode, int64_t mul_saturation_mode, int64_t mul_subnormals_mode, int64_t acc_saturation_mode, int64_t acc_subnormals_mode, int64_t mul_prng_bits, int64_t acc_prng_bits, int64_t block_size, bool outer_quant, int64_t outer_K, int64_t outer_P, int64_t outer_bias, bool outer_is_signed, int64_t outer_saturation_mode, int64_t outer_subnormals_mode, int64_t outer_prng_bits);
std::tuple<Tensor, Tensor> binaryK_conv_fma_counted_meta(Tensor a, Tensor b, int64_t conv_pass, c10::IntArrayRef out_size, c10::IntArrayRef stride, c10::IntArrayRef padding, c10::IntArrayRef dilation, int64_t groups, bool fma_quant, int64_t fma_K, int64_t fma_P, int64_t fma_bias, bool fma_is_signed, int64_t accumulate_algorithm, int64_t round_mode, int64_t fma_saturation_mode, int64_t fma_subnormals_mode, int64_t fma_prng_bits, int64_t block_size, bool outer_quant, int64_t outer_K, int64_t outer_P, int64_t outer_bias, bool outer_is_signed, int64_t outer_saturation_mode, int64_t outer_subnormals_mode, int64_t outer_prng_bits);
std::tuple<Tensor, Tensor> superfp_conv_counted_meta(Tensor a, Tensor b, int64_t conv_pass, c10::IntArrayRef out_size, c10::IntArrayRef stride, c10::IntArrayRef padding, c10::IntArrayRef dilation, int64_t groups, int64_t mul_man_bits, int64_t mul_exp_bits, int64_t mul_normal_binades, int64_t mul_bias, bool mul_is_signed, bool accumulate_quant, int64_t acc_man_bits, int64_t acc_exp_bits, int64_t acc_normal_binades, int64_t acc_bias, bool acc_is_signed, int64_t accumulate_algorithm, int64_t round_mode, int64_t mul_saturation_mode, int64_t acc_saturation_mode, int64_t mul_prng_bits, int64_t acc_prng_bits, int64_t block_size, bool outer_quant, int64_t outer_man_bits, int64_t outer_exp_bits, int64_t outer_normal_binades, int64_t outer_bias, bool outer_is_signed, int64_t outer_saturation_mode, int64_t outer_prng_bits);
std::tuple<Tensor, Tensor> superfp_conv_fma_counted_meta(Tensor a, Tensor b, int64_t conv_pass, c10::IntArrayRef out_size, c10::IntArrayRef stride, c10::IntArrayRef padding, c10::IntArrayRef dilation, int64_t groups, bool fma_quant, int64_t fma_man_bits, int64_t fma_exp_bits, int64_t fma_normal_binades, int64_t fma_bias, bool fma_is_signed, int64_t accumulate_algorithm, int64_t round_mode, int64_t fma_saturation_mode, int64_t fma_prng_bits, int64_t block_size, bool outer_quant, int64_t outer_man_bits, int64_t outer_exp_bits, int64_t outer_normal_binades, int64_t outer_bias, bool outer_is_signed, int64_t outer_saturation_mode, int64_t outer_prng_bits);

// Defined in custom_{matmul,conv}_counted_entry.cpp: the counted fixed-point ops.
std::tuple<Tensor, Tensor> fixedpoint_matmul_counted_meta(Tensor a, Tensor b, bool trans_a, bool trans_b, int64_t mul_wl, int64_t mul_fl, bool mul_is_signed, bool mul_symmetric, int64_t acc_wl, int64_t acc_fl, bool acc_is_signed, bool acc_symmetric, int64_t round_mode, int64_t mul_prng_bits, int64_t acc_prng_bits, bool wrap, bool integer);
std::tuple<Tensor, Tensor> fixedpoint_matmul_fma_counted_meta(Tensor a, Tensor b, bool trans_a, bool trans_b, int64_t fma_wl, int64_t fma_fl, bool fma_is_signed, bool fma_symmetric, int64_t round_mode, int64_t fma_prng_bits, bool wrap);
std::tuple<Tensor, Tensor> fixedpoint_conv_counted_meta(Tensor a, Tensor b, int64_t conv_pass, c10::IntArrayRef out_size, c10::IntArrayRef stride, c10::IntArrayRef padding, c10::IntArrayRef dilation, int64_t groups, int64_t mul_wl, int64_t mul_fl, bool mul_is_signed, bool mul_symmetric, int64_t acc_wl, int64_t acc_fl, bool acc_is_signed, bool acc_symmetric, int64_t round_mode, int64_t mul_prng_bits, int64_t acc_prng_bits, bool wrap, bool integer);
std::tuple<Tensor, Tensor> fixedpoint_conv_fma_counted_meta(Tensor a, Tensor b, int64_t conv_pass, c10::IntArrayRef out_size, c10::IntArrayRef stride, c10::IntArrayRef padding, c10::IntArrayRef dilation, int64_t groups, int64_t fma_wl, int64_t fma_fl, bool fma_is_signed, bool fma_symmetric, int64_t round_mode, int64_t fma_prng_bits, bool wrap);
