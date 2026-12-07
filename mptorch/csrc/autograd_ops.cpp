// What the ops do when they are handed a tensor that requires grad: the
// Autograd dispatch key of every op in this extension is one boxed kernel,
// which raises.
//
// The ops have backend kernels (CPU, CUDA and MPS) and Meta kernels, but no
// derivative. With no Autograd kernel at all, calling one under grad mode on
// an operand that requires grad still runs, returns a tensor that carries a
// grad_fn, and leaves that operand's `.grad` as None after `.backward()`.
// The only sign is a call-time UserWarning ("an autograd kernel was not
// registered to the Autograd key(s) but we are trying to backprop through
// it") from a deprecated path that a future PyTorch will remove. Anyone who
// built a quantized layer out of the raw ops would get a silently untrained
// model. Nor could the dispatcher infer a derivative: an op that simulates
// its own arithmetic is not differentiable in autograd's sense, and what its
// gradient should be (which format each gradient pass runs in) is a
// modelling choice, which `mptorch.quant.qmatmul` / `QMatmul` and
// `mptorch.quant.Quantizer` exist to let a caller make.
//
// The kernel therefore raises, and names the entry point that does carry a
// gradient. Falling through to the backend silently would keep exactly the
// lost gradient that is the bug.
//
// The check is `GradMode::is_enabled()` *and* requires_grad, which is what
// makes this safe inside the layers: a torch.autograd.Function's forward
// runs with grad mode disabled (its autograd keys are excluded), so
// `CustomArithLinear` / `CustomArithMatmul` / `Quantizer` call straight
// through to the backend on operands that require grad, and their own
// backward supplies the gradient.

#include <ATen/core/LegacyTypeDispatch.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/grad_mode.h>
#include <c10/util/SmallVector.h>
#include <torch/csrc/autograd/variable.h>
#include <torch/library.h>

namespace
{

  // True when any tensor argument of the call on the stack requires grad.
  // The op's arguments are the last schema().arguments().size() values on
  // the stack. The tensors come first, but the whole argument list is
  // scanned so that the check holds for any schema; an op with no tensor
  // arguments would simply never raise.
  bool any_requires_grad(const c10::OperatorHandle &op, const torch::jit::Stack &stack)
  {
    const auto n = op.schema().arguments().size();
    for (const c10::IValue &v : torch::jit::last(stack, n))
      if (v.isTensor() && v.toTensor().requires_grad())
        return true;
    return false;
  }

  // The boxed Autograd kernel: boxed (arguments on the stack, one kernel for
  // every schema), so that one function serves all 92 ops. It raises when a
  // gradient would be expected, with a message for what the op is (a GEMM, a
  // conv pass, the block GEMM, a block pack, the narrowing store, a fused
  // pointwise or PWL op, or an elementwise quantizer), and otherwise
  // redispatches to the backend kernel below the autograd keys, which is what
  // a plain fallthrough would have done.
  void raise_on_grad(const c10::OperatorHandle &op, c10::DispatchKeySet ks,
                     torch::jit::Stack *stack)
  {
    if (at::GradMode::is_enabled() && any_requires_grad(op, *stack))
    {
      const std::string &name = op.schema().operator_name().name;
      const bool block_gemm = name.find("custom_matmul_block") != std::string::npos;
      const bool matmul = name.find("custom_matmul") != std::string::npos && !block_gemm;
      const bool conv = name.find("custom_conv") != std::string::npos;
      const bool narrow = name.find("narrow_float64") != std::string::npos;
      const bool block = name.find("::block_") != std::string::npos;
      const bool pointwise = name.find("_pointwise") != std::string::npos;
      const bool pwl = name.find("_pwl") != std::string::npos;
      TORCH_CHECK(
          false, name, " is not differentiable: ",
          matmul ? "it simulates the arithmetic of its own reduction, so which format each "
                   "gradient pass runs in is a choice rather than a derivative. Use "
                   "mptorch.quant.qmatmul (or QMatmul), which computes each gradient in the "
                   "format its own hook names"
          : conv ? "it is one pass of a convolution in simulated arithmetic, and the other two "
                   "passes are ops of their own. Use mptorch.quant.QConv1d/2d/3d with "
                   "mptorch.quant.conv_formats, which runs all three"
          : block_gemm
              ? "it multiplies packed block-format operands, which carry no gradient. Use "
                "mptorch.quant.qmatmul with a BlockMac (or block_gemm_formats on a QLinear), "
                "which computes each gradient in the format its own hook names"
          : block ? "packing to a block format has a zero derivative almost everywhere, so a "
                    "gradient through it is a modelling choice. Use mptorch.quant.Quantizer with "
                    "a BlockQuant, which applies one format in the forward pass and one of your "
                    "choosing in the backward"
          : narrow ? "it is the store of a result mptorch.quant computed in binary64, which "
                     "its own entry points call where no gradient flows. Use Tensor.to for a "
                     "differentiable conversion"
          : pointwise
              ? "it computes an operation and rounds its result in one pass, and the gradient "
                "of a rounding is a modelling choice. Use mptorch.quant.qadd, qsub, qmul, qdiv "
                "or qsqrt, which round each gradient with their grad_quant slot"
          : pwl ? "it evaluates a lookup table and rounds the result in one pass, and the "
                  "gradient of either is a modelling choice. Use mptorch.quant.qpwl, which takes "
                  "the gradient of the table's function and rounds it with its grad_quant slot"
                   : "rounding to a coarse format has a zero derivative almost everywhere, so a "
                     "gradient through it is a modelling choice. Use mptorch.quant.Quantizer, "
                     "which applies one format in the forward pass and one of your choosing in "
                     "the backward",
          ". Detach the operand if no gradient was wanted.");
    }
    op.redispatchBoxed(ks & c10::after_autograd_keyset, stack);
  }

  // The ADInplaceOrView kernel of the four in-place quantizers: the op below
  // the key, then one version more on every argument its schema marks as
  // written (`Tensor(a!)`). torch's boxed fallback for the key,
  // autogradNotImplementedInplaceOrViewFallback, increments only an op's
  // mutable returns, and these ops return nothing (quant_ops.cpp says why).
  void bump_written_arguments(const c10::OperatorHandle &op, c10::DispatchKeySet ks,
                              torch::jit::Stack *stack)
  {
    const c10::FunctionSchema &schema = op.schema();
    const size_t n = schema.arguments().size();
    const size_t first = stack->size() - n;
    c10::SmallVector<at::Tensor, 1> written;
    for (size_t i = 0; i < n; ++i)
      if (schema.is_mutable({c10::SchemaArgType::input, i}))
        written.push_back((*stack)[first + i].toTensor());
    {
      at::AutoDispatchBelowADInplaceOrView guard;
      op.redispatchBoxed(ks & c10::after_ADInplaceOrView_keyset, stack);
    }
    for (const at::Tensor &t : written)
      torch::autograd::impl::bump_version(t);
  }

} // namespace

// Every op the library declares (quant_ops.cpp) gets the same kernel under
// the Autograd key. An op added there without a line here falls back to the
// run-with-a-warning behaviour described at the top of this file.
TORCH_LIBRARY_IMPL(mptorch, Autograd, m)
{
  const auto kernel = []
  { return torch::CppFunction::makeFromBoxedFunction<&raise_on_grad>(); };
  m.impl("binaryK_quant", kernel());
  m.impl("superfp_quant", kernel());
  m.impl("binaryK_quant_", kernel());
  m.impl("superfp_quant_", kernel());
  m.impl("fixedpoint_quant", kernel());
  m.impl("fixedpoint_quant_", kernel());
  m.impl("ocp_quant", kernel());
  m.impl("ocp_quant_", kernel());
  m.impl("narrow_float64", kernel());
  m.impl("_compute_scale", kernel());
  m.impl("custom_matmul_binaryK", kernel());
  m.impl("custom_matmul_superfp", kernel());
  m.impl("custom_matmul_binaryK_fma", kernel());
  m.impl("custom_matmul_superfp_fma", kernel());
  m.impl("custom_matmul_binaryK_mixed", kernel());
  m.impl("custom_matmul_superfp_mixed", kernel());
  m.impl("custom_matmul_binaryK_fma_mixed", kernel());
  m.impl("custom_matmul_superfp_fma_mixed", kernel());
  m.impl("custom_matmul_binaryK_accumulated", kernel());
  m.impl("custom_matmul_superfp_accumulated", kernel());
  m.impl("custom_matmul_binaryK_fma_accumulated", kernel());
  m.impl("custom_matmul_superfp_fma_accumulated", kernel());
  m.impl("custom_conv_binaryK", kernel());
  m.impl("custom_conv_binaryK_mixed", kernel());
  m.impl("custom_conv_binaryK_fma", kernel());
  m.impl("custom_conv_binaryK_fma_mixed", kernel());
  m.impl("custom_conv_superfp", kernel());
  m.impl("custom_conv_superfp_mixed", kernel());
  m.impl("custom_conv_superfp_fma", kernel());
  m.impl("custom_conv_superfp_fma_mixed", kernel());
  m.impl("block_pack", kernel());
  m.impl("block_unpack", kernel());
  m.impl("block_quant", kernel());
  m.impl("block_quant_", kernel());
  m.impl("custom_matmul_block", kernel());
  m.impl("custom_matmul_binaryK_superfp", kernel());
  m.impl("custom_matmul_superfp_binaryK", kernel());
  m.impl("custom_matmul_binaryK_superfp_accumulated", kernel());
  m.impl("custom_matmul_superfp_binaryK_accumulated", kernel());
  m.impl("custom_conv_binaryK_superfp", kernel());
  m.impl("custom_conv_superfp_binaryK", kernel());
  m.impl("custom_matmul_binaryK_odd", kernel());
  m.impl("custom_matmul_superfp_odd", kernel());
  m.impl("custom_matmul_binaryK_fma_odd", kernel());
  m.impl("custom_matmul_superfp_fma_odd", kernel());
  m.impl("_carrier_odd", kernel());
  m.impl("_stochastic_cast", kernel());
  m.impl("custom_matmul_binaryK_mixed_odd", kernel());
  m.impl("custom_matmul_superfp_mixed_odd", kernel());
  m.impl("custom_matmul_binaryK_fma_mixed_odd", kernel());
  m.impl("custom_matmul_superfp_fma_mixed_odd", kernel());
  m.impl("custom_matmul_binaryK_superfp_odd", kernel());
  m.impl("custom_matmul_superfp_binaryK_odd", kernel());
  m.impl("custom_conv_binaryK_odd", kernel());
  m.impl("custom_conv_superfp_odd", kernel());
  m.impl("custom_conv_binaryK_fma_odd", kernel());
  m.impl("custom_conv_superfp_fma_odd", kernel());
  m.impl("custom_conv_binaryK_mixed_odd", kernel());
  m.impl("custom_conv_superfp_mixed_odd", kernel());
  m.impl("custom_conv_binaryK_fma_mixed_odd", kernel());
  m.impl("custom_conv_superfp_fma_mixed_odd", kernel());
  m.impl("custom_conv_binaryK_superfp_odd", kernel());
  m.impl("custom_conv_superfp_binaryK_odd", kernel());
  m.impl("custom_matmul_binaryK_accumulated_odd", kernel());
  m.impl("custom_matmul_superfp_accumulated_odd", kernel());
  m.impl("custom_matmul_binaryK_fma_accumulated_odd", kernel());
  m.impl("custom_matmul_superfp_fma_accumulated_odd", kernel());
  m.impl("custom_matmul_binaryK_superfp_accumulated_odd", kernel());
  m.impl("custom_matmul_superfp_binaryK_accumulated_odd", kernel());
  m.impl("binaryK_quant_scaled", kernel());
  m.impl("superfp_quant_scaled", kernel());
  m.impl("fixedpoint_quant_scaled", kernel());
  m.impl("ocp_quant_scaled", kernel());
  m.impl("binaryK_quant_scaled_1pass", kernel());
  m.impl("superfp_quant_scaled_1pass", kernel());
  m.impl("fixedpoint_quant_scaled_1pass", kernel());
  m.impl("ocp_quant_scaled_1pass", kernel());
  m.impl("block_project", kernel());
  m.impl("custom_matmul_fixedpoint", kernel());
  m.impl("custom_matmul_fixedpoint_fma", kernel());
  m.impl("custom_conv_fixedpoint", kernel());
  m.impl("custom_conv_fixedpoint_fma", kernel());
  m.impl("binaryK_pointwise", kernel());
  m.impl("superfp_pointwise", kernel());
  m.impl("fixedpoint_pointwise", kernel());
  m.impl("ocp_pointwise", kernel());
  m.impl("binaryK_pwl", kernel());
  m.impl("superfp_pwl", kernel());
  m.impl("fixedpoint_pwl", kernel());
  m.impl("ocp_pwl", kernel());
  m.impl("custom_matmul_binaryK_counted", kernel());
  m.impl("custom_matmul_superfp_counted", kernel());
  m.impl("custom_matmul_binaryK_fma_counted", kernel());
  m.impl("custom_matmul_superfp_fma_counted", kernel());
  m.impl("custom_conv_binaryK_counted", kernel());
  m.impl("custom_conv_binaryK_fma_counted", kernel());
  m.impl("custom_conv_superfp_counted", kernel());
  m.impl("custom_conv_superfp_fma_counted", kernel());
  m.impl("custom_matmul_fixedpoint_counted", kernel());
  m.impl("custom_matmul_fixedpoint_fma_counted", kernel());
  m.impl("custom_conv_fixedpoint_counted", kernel());
  m.impl("custom_conv_fixedpoint_fma_counted", kernel());
}

// The four in-place quantizers also need a kernel for the ADInplaceOrView
// key, which is where ATen's own in-place ops increment their tensor's
// version counter. The backend kernels write through data_ptr() and bypass
// ATen entirely, so nothing else would increment it: a tensor saved for
// backward and then quantized in place would be used as if it still held
// what was saved, instead of raising "one of the variables needed for
// gradient computation has been modified by an inplace operation".
// bump_written_arguments reads the schema's `Tensor(a!)` annotation and
// increments the counter.
TORCH_LIBRARY_IMPL(mptorch, ADInplaceOrView, m)
{
  const auto kernel = []
  { return torch::CppFunction::makeFromBoxedFunction<&bump_written_arguments>(); };
  m.impl("binaryK_quant_", kernel());
  m.impl("superfp_quant_", kernel());
  m.impl("block_quant_", kernel());
  m.impl("fixedpoint_quant_", kernel());
  m.impl("ocp_quant_", kernel());
}
