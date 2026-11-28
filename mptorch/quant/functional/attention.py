"""Quantized scaled dot-product attention with per-part rounding.

:func:`qattention` implements ``F.scaled_dot_product_attention`` using MPTorch's
existing primitives, each with its own formats and backward pass: the ``q @ k^T``
product (the ``Function`` backing :class:`~mptorch.quant.QMatmul`), scaling
(:func:`~mptorch.quant.qmul`), masking, softmax (:func:`~mptorch.quant.qsoftmax`),
dropout, and the product with ``v``. It matches the step-by-step arithmetic of
Transformers eager attention, so SDPA models produce bit-identical results (including
gradients) to their eager counterparts under
:meth:`~mptorch.quant.Recipe.attention_parts`.

See :doc:`/kernels/attention` for the user guide.
"""

import dataclasses
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from mptorch.number import BlockFormat

from .._labels import _quant_label
from ..mac import BlockMac
from ..modules.format import QMatmulFormats
from ..modules.linear import CustomArithLinear
from ..modules.matmul import CustomArithMatmul
from ..ops._checks import _checked_carrier
from ._flash import _bias, _flash_attention, _repeated
from .norm import SoftmaxFormats, qsoftmax
from .pointwise import PointwiseFormats, qmul
from .reduce import _checked_quant_slot

if TYPE_CHECKING:
    from ..instrument.recipe import GemmFormats

__all__ = ["AttentionFormats", "FlashFormats", "qattention"]

_NARROW = (torch.float16, torch.bfloat16)


# The default of `AttentionFormats.uniform`'s gradient arguments: the forward's.
_SAME: Any = object()

_PARTS = ("qk", "scores", "softmax", "pv")


def _part_types() -> dict[str, type]:
    # imported here: recipe imports this module
    from ..instrument.recipe import GemmFormats

    return {
        "qk": GemmFormats,
        "scores": PointwiseFormats,
        "softmax": SoftmaxFormats,
        "pv": GemmFormats,
    }


@dataclass(frozen=True, kw_only=True)
class FlashFormats:
    """Tiled online-softmax attention following FlashAttention-2.

    Passed as ``flash`` on :class:`AttentionFormats`, this makes
    :func:`~mptorch.quant.qattention` follow FlashAttention-2's tiled order
    (Algorithms 1 and 2 of arXiv:2307.08691). Queries are processed in tiles of
    ``block_q`` rows and keys/values in tiles of ``block_kv`` rows. Each query tile
    maintains a running maximum ``m``, running sum ``l``, and running output ``O``,
    rescaling by ``alpha = exp(m - m')`` whenever ``m`` increases and dividing
    ``O / l`` once at the end. The full score matrix is never materialized. The
    backward pass recomputes probabilities tile by tile from the saved logsumexp
    ``L = m + log(l)``.

    The other parts of :class:`AttentionFormats` retain their roles per tile (see the
    mapping table in :doc:`/kernels/attention`). The three slots below round the
    online-softmax steps unique to flash attention, each computed in the carrier and
    rounded once. Each accepts a :class:`~mptorch.quant.Quant`, a
    :class:`~mptorch.Number` (converted to ``Quant(fmt)``), a callable, or ``None``.

    Args:
        block_q: Number of rows per query tile. Default: ``64``.
        block_kv: Number of rows per key/value tile. Default: ``64``.
        rescale: Rounds ``alpha = exp(m - m')``. Default: ``None``.
        combine: Rounds each running update: ``alpha * l + rowsum(P)``,
            ``alpha * O + P @ v``, and tile-level accumulations into the ``q``, ``k``,
            and ``v`` gradients in the backward pass. Default: ``None``.
        lse: Rounds the saved logsumexp tensor. Default: ``None``.
        carrier: Carrier dtype for tiles and running state: ``None`` uses the
            operands' default carrier (binary32 for float16/bfloat16/float32,
            binary64 for float64), while ``torch.float64`` forces binary64.
            Default: ``None``.

    Raises:
        TypeError: For a non-``int`` block size, or a slot that is not a ``Quant``,
            format, callable, or ``None``.
        ValueError: For a block size below 1, or a ``Quant`` with a conflicting
            carrier.

    Example::

        >>> from mptorch import BinaryK
        >>> from mptorch.quant import AttentionFormats, FlashFormats
        >>> af = AttentionFormats(flash=FlashFormats(block_kv=128, combine=BinaryK(16, 11)))
    """

    block_q: int = 64
    block_kv: int = 64
    rescale: Any = None
    combine: Any = None
    lse: Any = None
    carrier: torch.dtype | None = None

    def __post_init__(self) -> None:
        for name in ("block_q", "block_kv"):
            size = getattr(self, name)
            if type(size) is not int:
                raise TypeError(f"FlashFormats' {name} is an int, got {size!r}")
            if size < 1:
                raise ValueError(f"FlashFormats' {name} is at least 1, got {size}")
        carrier = _checked_carrier(self.carrier)
        for name in ("rescale", "combine", "lse"):
            object.__setattr__(self, name, _checked_quant_slot(getattr(self, name), carrier, name))

    def label(self) -> str:
        """A one-line summary, for reports."""
        parts = [f"tiles {self.block_q}x{self.block_kv}"]
        parts += [
            f"{name} {_quant_label(getattr(self, name))}"
            for name in ("rescale", "combine", "lse")
            if getattr(self, name) is not None
        ]
        if self.carrier is not None:
            parts.append(f"carrier {str(self.carrier).removeprefix('torch.')}")
        return ", ".join(parts)


@dataclass(frozen=True, kw_only=True)
class AttentionFormats:
    """Per-part rounding configuration for scaled dot-product attention.

    :func:`~mptorch.quant.qattention` computes ``softmax(q @ k^T * scale + mask) @ v``
    using these parts. Any part left ``None`` delegates to PyTorch; when all parts are
    ``None``, attention calls ``F.scaled_dot_product_attention`` directly. Used for a
    recipe's ``attention`` kind (covering SDPA and the core of
    ``nn.MultiheadAttention``), and unpacked onto eager attention submodules by
    :meth:`~mptorch.quant.Recipe.attention_parts`.

    Args:
        qk: Formats for ``q @ k^T`` (:class:`~mptorch.quant.GemmFormats` or ``None``).
            ``input_quant`` rounds ``q``, ``weight_quant`` rounds ``k``, and
            ``output_quant`` rounds the product. In the backward pass, ``igrad_mac``
            and ``wgrad_mac`` compute the ``q`` and ``k`` gradients, while
            ``igrad_quant`` and ``wgrad_quant`` round the incoming score gradient.
            Default: ``None`` (PyTorch matmul).
        scores: Formats for score scaling (:class:`~mptorch.quant.PointwiseFormats` or
            ``None``). Default: ``None`` (PyTorch multiply).
        softmax: Formats for softmax over masked scores
            (:class:`~mptorch.quant.SoftmaxFormats` or ``None``). Default: ``None``
            (PyTorch softmax).
        pv: Formats for ``p @ v`` (:class:`~mptorch.quant.GemmFormats` or ``None``).
            ``input_quant`` rounds post-dropout probabilities, ``weight_quant`` rounds
            ``v``, and ``output_quant`` rounds the output. In the backward pass,
            ``igrad_mac`` and ``wgrad_mac`` compute the probability and ``v``
            gradients, with gradient quantizers rounding the incoming output gradient.
            Default: ``None`` (PyTorch matmul).
        flash: Optional :class:`FlashFormats` enabling tiled FlashAttention-2
            execution, where the other parts round each tile's steps. Default:
            ``None`` (standard materialized path).

    Raises:
        TypeError: If any part is not an instance of its expected class or ``None``.
        ValueError: If ``qk`` or ``pv`` carries a palette ``fwd_mac``.

    Example::

        >>> from mptorch import BinaryK
        >>> from mptorch.quant import AttentionFormats, Quant, SplitMac
        >>> p8 = BinaryK(8, 4)
        >>> af = AttentionFormats.uniform(SplitMac(p8, BinaryK(16, 11)), Quant(p8))
    """

    qk: "GemmFormats | None" = None  # noqa: UP037
    scores: PointwiseFormats | None = None
    softmax: SoftmaxFormats | None = None
    pv: "GemmFormats | None" = None  # noqa: UP037
    flash: FlashFormats | None = None
    # The two products' containers, built once here so that a call (functional,
    # or simulate's, perhaps while Dynamo traces) builds none: a container built
    # during a trace gave wrong gradients. A converted layer builds its own.
    # Flash multiplies each tile of probabilities by v with _pv_tile, pv's
    # container without its output_quant, which rounds the output once, and
    # each tile of q by k with _qk_tile, qk's container without its rotation,
    # which flash applies to q and k whole, outside its loop.
    _qk: QMatmulFormats | None = field(init=False, repr=False, compare=False, default=None)
    _pv: QMatmulFormats | None = field(init=False, repr=False, compare=False, default=None)
    _qk_tile: QMatmulFormats | None = field(init=False, repr=False, compare=False, default=None)
    _pv_tile: QMatmulFormats | None = field(init=False, repr=False, compare=False, default=None)

    def __post_init__(self) -> None:
        for name, cls in _part_types().items():
            value = getattr(self, name)
            if value is not None and not isinstance(value, cls):
                raise TypeError(
                    f"AttentionFormats' {name} is a {cls.__name__} or None, "
                    f"got {type(value).__name__}"
                )
        for name in ("qk", "pv"):
            part = getattr(self, name)
            if part is not None and part.palette:
                raise ValueError(
                    f"AttentionFormats' {name} has a palette fwd_mac, whose map is a layer's: "
                    "an AttentionFormats builds its products' containers once, for every "
                    f"attention it is given to, so it has no map to hold. Give {name} a single "
                    "format, or write the attention as two torch.matmul calls and give each "
                    "site a palette with Recipe.override(where, site=..., matmul=...)"
                )
        if self.flash is not None and not isinstance(self.flash, FlashFormats):
            raise TypeError(
                "AttentionFormats' flash is a FlashFormats or None, "
                f"got {type(self.flash).__name__}"
            )
        object.__setattr__(self, "_qk", None if self.qk is None else self.qk.matmul())
        object.__setattr__(self, "_pv", None if self.pv is None else self.pv.matmul())
        if self.flash is not None and self.qk is not None:
            unrotated = self.qk.rotation is None
            tile = self._qk if unrotated else dataclasses.replace(self.qk, rotation=None).matmul()
            object.__setattr__(self, "_qk_tile", tile)
        if self.flash is not None and self.pv is not None:
            tile = dataclasses.replace(self.pv, output_quant=None).matmul()
            object.__setattr__(self, "_pv_tile", tile)

    @classmethod
    def uniform(
        cls, mac: Any, quant: Any = None, *, grad_mac: Any = _SAME, grad_quant: Any = _SAME
    ) -> AttentionFormats:
        """Build an ``AttentionFormats`` sharing ``mac`` and ``quant`` across products and softmax.

        Both ``qk`` and ``pv`` use ``GemmFormats.uniform(mac, quant, ...)``, and
        ``softmax`` uses ``SoftmaxFormats.uniform(mac, quant, ...)`` in the carrier
        of ``mac``; score scaling is left unrounded. ``grad_mac`` and ``grad_quant``
        override backward-pass arithmetic just as in
        :meth:`~mptorch.quant.GemmFormats.uniform`, with ``grad_quant`` also setting
        softmax backward roundings. When ``mac`` is a ``BlockMac`` or ``BlockFormat``,
        only the two matrix products are quantized and softmax stays native PyTorch.
        """
        from ..instrument.recipe import GemmFormats  # imported here: recipe imports this module

        grad_mac = mac if grad_mac is _SAME else grad_mac
        grad_quant = quant if grad_quant is _SAME else grad_quant
        gemm = GemmFormats.uniform(mac, quant, grad_mac=grad_mac, grad_quant=grad_quant)
        softmax = None
        if not isinstance(mac, BlockMac | BlockFormat):
            softmax = SoftmaxFormats.uniform(
                mac, quant, grad=grad_quant, carrier=getattr(mac, "carrier", None)
            )
        return cls(qk=gemm, softmax=softmax, pv=gemm)

    @property
    def _plain(self) -> bool:
        """Whether every part is ``None``: the attention is PyTorch's."""
        return (
            self.qk is None
            and self.scores is None
            and self.softmax is None
            and self.pv is None
            and self.flash is None
        )

    def label(self) -> str:
        """A one-line summary of the formats, for reports."""
        parts = [
            f"{name} [{getattr(self, name).label()}]"
            for name in (*_PARTS, "flash")
            if getattr(self, name) is not None
        ]
        return "; ".join(parts) or "torch"


def qattention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    formats: AttentionFormats | None = None,
    *,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """Compute ``F.scaled_dot_product_attention(q, k, v, ...)`` with per-part rounding.

    Executes the following sequence of ops:

    1. If ``enable_gqa`` is ``True``, repeats ``k`` and ``v`` across query head
       groups matching Transformers' ``repeat_kv`` (query head ``h`` reads key head
       ``h // G``).
    2. Computes ``s = q @ k^T`` using ``formats.qk``.
    3. Multiplies ``s * scale`` using ``formats.scores``, defaulting to
       ``1 / sqrt(E)``. Scaling happens after the GEMM (matching Transformers eager
       attention), whereas PyTorch's math kernel scales ``q`` and ``k`` by
       ``sqrt(scale)`` beforehand.
    4. Adds the mask in the scores' dtype: boolean masks (``True`` attends) and
       ``is_causal`` convert to ``0`` and ``-inf``, while float masks add directly.
    5. Runs softmax using ``formats.softmax`` (in float32 for float16/bfloat16
       scores, then cast back, matching Llama eager attention). Fully masked rows
       output zeros with zero gradients, matching PyTorch kernels.
    6. Applies PyTorch dropout when ``dropout_p > 0`` regardless of training mode,
       matching SDPA.
    7. Computes ``p @ v`` using ``formats.pv``.

    When ``formats.flash`` is set, attention runs in FlashAttention-2's tiled order
    without materializing the full score matrix (see :class:`FlashFormats` and
    :doc:`/kernels/attention`). Flash mode requires ``dropout_p == 0`` and does not
    propagate gradients into a float ``attn_mask``.

    Each step stores its output in the operands' dtype while computing and rounding in
    its own carrier. With ``formats=None`` (or every part ``None``), this calls
    PyTorch's SDPA directly. The backward pass uses the closed-form gradients of the
    two products and softmax under their respective formats, and PyTorch autograd for
    the remaining steps.

    An SDPA model and its eager counterpart under
    :meth:`~mptorch.quant.Recipe.attention_parts` produce bit-identical results except
    in four cases. First, an ``elementwise`` rule on the attention module rounds eager
    ``* scaling`` and ``+ mask`` but not this function. Second, under directed
    rounding, ``softmax.sub`` may round an eager mask's ``finfo.min`` to a finite
    value whereas ``-inf`` stays infinite here. Third, GPT-2's eager softmax omits
    ``dtype`` on float16/bfloat16 scores. Fourth, float64 Llama's eager softmax
    explicitly casts to float32.

    Args:
        q: Query tensor of shape ``[..., L, E]`` (or ``[..., H, L, E]`` with
            ``enable_gqa=True``).
        k: Key tensor of shape ``[..., S, E]`` (or ``[..., Hkv, S, E]`` with
            ``enable_gqa=True`` where ``Hkv`` divides ``H``), matching the dtype of
            ``q``.
        v: Value tensor of shape ``[..., S, Ev]`` (or ``[..., Hkv, S, Ev]`` with
            ``enable_gqa=True``), matching the dtype of ``q``.
        formats: Per-part rounding configuration (:class:`AttentionFormats` or
            ``None``). Default: ``None`` (native PyTorch SDPA).
        attn_mask: Optional boolean mask (``True`` attends) or additive float mask
            broadcastable to ``[..., L, S]``. Default: ``None``.
        dropout_p: Dropout probability applied to attention weights. Default: ``0.0``.
        is_causal: Apply a causal mask above the top-left-aligned diagonal.
            Default: ``False``.
        scale: Score scaling factor. Default: ``None`` (``1 / sqrt(E)``).
        enable_gqa: Repeat ``k`` and ``v`` heads across groups of query heads.
            Default: ``False``.

    Returns:
        Tensor: Attention output of shape ``[..., L, Ev]`` in the operands' dtype.

    Raises:
        TypeError: If ``formats`` is not an ``AttentionFormats`` or ``None``.
        RuntimeError: If both ``attn_mask`` and ``is_causal=True`` are given, or if
            ``enable_gqa=True`` has head counts that do not divide evenly.

    Example::

        >>> import torch
        >>> from mptorch import BinaryK
        >>> from mptorch.quant import AttentionFormats, Quant, SplitMac, qattention
        >>> p8 = BinaryK(8, 4)
        >>> af = AttentionFormats.uniform(SplitMac(p8, BinaryK(16, 11)), Quant(p8))
        >>> q, k, v = torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8)
        >>> qattention(q, k, v, af).shape
        torch.Size([1, 2, 4, 8])
    """
    with torch._C.DisableTorchFunction():  # the op, not the calls it makes
        if formats is not None and not isinstance(formats, AttentionFormats):
            raise TypeError(
                f"qattention's formats is an AttentionFormats or None, got {type(formats).__name__}"
            )
        if formats is None or formats._plain:
            gqa = {"enable_gqa": True} if enable_gqa else {}
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask, dropout_p, is_causal, scale=scale, **gqa
            )
        if formats.flash is not None:
            return _flash_attention(
                q, k, v, formats, attn_mask, dropout_p, is_causal, scale, enable_gqa
            )
        out, _ = _attention(
            q,
            k,
            v,
            formats._qk,
            formats.scores,
            formats.softmax,
            formats._pv,
            attn_mask,
            dropout_p,
            is_causal,
            scale,
            enable_gqa,
        )
        return out


def _attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qk: QMatmulFormats | None,
    scores: Any,
    softmax: Any,
    pv: QMatmulFormats | None,
    attn_mask: torch.Tensor | None,
    dropout_p: float,
    is_causal: bool,
    scale: float | None,
    enable_gqa: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`qattention`'s steps, given the two products' containers:
    ``(output, probabilities)``, the probabilities after dropout. Called with
    torch function modes disabled."""
    if attn_mask is not None and is_causal:
        raise RuntimeError(
            "qattention was given both attn_mask and is_causal=True: is_causal is a mask of "
            "its own -- pass one of them, as F.scaled_dot_product_attention requires"
        )
    if enable_gqa:
        k, v = _repeated(q, k, "k"), _repeated(q, v, "v")
    s = torch.matmul(q, k.mT) if qk is None else CustomArithMatmul.apply(q, k.mT, qk)
    scale = 1.0 / math.sqrt(q.size(-1)) if scale is None else scale
    if scores is None:
        s = s * scale
    else:
        s = qmul(s, scale, scores.quant, scores.grad_quant, **scores._keywords)
    dead = None
    if attn_mask is not None:
        s = s + _bias(attn_mask, s)
        # A row the mask leaves without a score: zeros, as PyTorch's kernels give.
        # Its scores are replaced before the softmax as well as after it,
        # since a row of -inf would leave NaN in the softmax's graph, and its
        # backward would carry NaN into every gradient of q and k.
        dead = s.isneginf().all(-1, keepdim=True)
        s = s.masked_fill(dead, 0.0)
    elif is_causal:
        allowed = torch.ones(s.size(-2), s.size(-1), dtype=torch.bool, device=s.device).tril()
        s = s + _bias(allowed, s)
    p = _softmax(s, softmax)
    if dead is not None:
        p = p.masked_fill(dead, 0.0)
    if dropout_p > 0.0:
        p = F.dropout(p, dropout_p)
    out = torch.matmul(p, v) if pv is None else CustomArithMatmul.apply(p, v, pv)
    return out, p


def _softmax(s: torch.Tensor, formats: Any) -> torch.Tensor:
    """The scores' softmax over their last dimension, as Llama's eager
    attention spells it: in float32 for float16 and bfloat16 scores, then
    stored in their dtype."""
    narrow = s.dtype in _NARROW
    dtype = torch.float32 if narrow else None
    p = F.softmax(s, -1, dtype=dtype) if formats is None else qsoftmax(s, -1, formats, dtype=dtype)
    return p.to(s.dtype) if narrow else p


# --- nn.MultiheadAttention ---------------------------------------------------------------


def _linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, formats: Any):
    """A projection: ``F.linear``, or a ``QLinear``'s Function over ``formats``."""
    return F.linear(x, w, b) if formats is None else CustomArithLinear.apply(x, w, b, formats)


def _in_projection_packed(q, k, v, w, b, formats):
    """``F._in_projection_packed`` with each projection over ``formats``: one
    product over the packed weight when ``q is k is v``, a split one when
    ``k is v``, three otherwise, as PyTorch's."""
    E = q.size(-1)
    if k is v:
        if q is k:
            proj = _linear(q, w, b, formats)
            proj = proj.unflatten(-1, (3, E)).unsqueeze(0).transpose(0, -2).squeeze(-2)
            proj = proj.contiguous()
            return proj[0], proj[1], proj[2]
        w_q, w_kv = w.split([E, E * 2])
        b_q, b_kv = (None, None) if b is None else b.split([E, E * 2])
        q_proj = _linear(q, w_q, b_q, formats)
        kv_proj = _linear(k, w_kv, b_kv, formats)
        kv_proj = kv_proj.unflatten(-1, (2, E)).unsqueeze(0).transpose(0, -2).squeeze(-2)
        kv_proj = kv_proj.contiguous()
        return q_proj, kv_proj[0], kv_proj[1]
    w_q, w_k, w_v = w.chunk(3)
    b_q, b_k, b_v = (None, None, None) if b is None else b.chunk(3)
    return (
        _linear(q, w_q, b_q, formats),
        _linear(k, w_k, b_k, formats),
        _linear(v, w_v, b_v, formats),
    )


def _qmha_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    embed_dim_to_check: int,
    num_heads: int,
    in_proj_weight: torch.Tensor | None,
    in_proj_bias: torch.Tensor | None,
    bias_k: torch.Tensor | None,
    bias_v: torch.Tensor | None,
    add_zero_attn: bool,
    dropout_p: float,
    out_proj_weight: torch.Tensor,
    out_proj_bias: torch.Tensor | None,
    training: bool = True,
    key_padding_mask: torch.Tensor | None = None,
    need_weights: bool = True,
    attn_mask: torch.Tensor | None = None,
    use_separate_proj_weight: bool = False,
    q_proj_weight: torch.Tensor | None = None,
    k_proj_weight: torch.Tensor | None = None,
    v_proj_weight: torch.Tensor | None = None,
    static_k: torch.Tensor | None = None,
    static_v: torch.Tensor | None = None,
    average_attn_weights: bool = True,
    is_causal: bool = False,
    *,
    in_proj: Any = None,
    out_proj: Any = None,
    attention: AttentionFormats | None = None,
    qk: QMatmulFormats | None = None,
    pv: QMatmulFormats | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``F.multi_head_attention_forward``, its projections and its core in
    mptorch's arithmetic.

    PyTorch's function, line for line, except where it computes: each
    projection is ``F.linear`` without formats and a ``QLinear``'s Function
    over them with (``in_proj`` for the in-projections, one container, or one
    per projection with separate weights; ``out_proj`` for the output's),
    and the core is PyTorch's own without ``attention`` and
    :func:`qattention`'s steps with it, over ``qk``'s and ``pv``'s
    containers, with the scale ``1/sqrt(head_dim)``. Called with torch
    function modes disabled.
    """
    # torch's own check (functional.pyi does not declare it)
    is_batched = F._mha_shape_check(  # ty: ignore[missing-attribute]
        query, key, value, key_padding_mask, attn_mask, num_heads
    )
    if not is_batched:
        query, key, value = query.unsqueeze(1), key.unsqueeze(1), value.unsqueeze(1)
        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.unsqueeze(0)
    tgt_len, bsz, embed_dim = query.shape
    src_len = key.shape[0]
    key_padding_mask = F._canonical_mask(
        mask=key_padding_mask,
        mask_name="key_padding_mask",
        other_type=F._none_or_dtype(attn_mask),
        other_name="attn_mask",
        target_type=query.dtype,
    )
    if is_causal and attn_mask is None:
        raise RuntimeError(
            "is_causal=True is a hint that attn_mask is the causal mask, and no attn_mask was "
            "given: pass the mask too, as nn.MultiheadAttention requires"
        )
    if is_causal and key_padding_mask is None and not need_weights:
        attn_mask = None
    else:
        attn_mask = F._canonical_mask(
            mask=attn_mask,
            mask_name="attn_mask",
            other_type=None,
            other_name="",
            target_type=query.dtype,
            check_other=False,
        )
        if key_padding_mask is not None:
            is_causal = False
    if embed_dim != embed_dim_to_check:
        raise AssertionError(
            f"was expecting embedding dimension of {embed_dim_to_check}, but got {embed_dim}"
        )
    head_dim = embed_dim // num_heads
    if head_dim * num_heads != embed_dim:
        raise AssertionError(f"embed_dim {embed_dim} not divisible by num_heads {num_heads}")

    if not use_separate_proj_weight:
        if in_proj_weight is None:
            raise AssertionError("use_separate_proj_weight is False but in_proj_weight is None")
        formats = in_proj[0] if isinstance(in_proj, tuple) else in_proj
        q, k, v = _in_projection_packed(query, key, value, in_proj_weight, in_proj_bias, formats)
    else:
        if q_proj_weight is None or k_proj_weight is None or v_proj_weight is None:
            raise AssertionError("use_separate_proj_weight is True but a projection weight is None")
        b_q, b_k, b_v = (None, None, None) if in_proj_bias is None else in_proj_bias.chunk(3)
        f_q, f_k, f_v = in_proj if isinstance(in_proj, tuple) else (in_proj,) * 3
        q = _linear(query, q_proj_weight, b_q, f_q)
        k = _linear(key, k_proj_weight, b_k, f_k)
        v = _linear(value, v_proj_weight, b_v, f_v)

    if attn_mask is not None:
        if attn_mask.dim() == 2:
            if attn_mask.shape != (tgt_len, src_len):
                raise RuntimeError(
                    f"The shape of the 2D attn_mask is {attn_mask.shape}, but should be "
                    f"{(tgt_len, src_len)}."
                )
            attn_mask = attn_mask.unsqueeze(0)
        elif attn_mask.dim() == 3:
            if attn_mask.shape != (bsz * num_heads, tgt_len, src_len):
                raise RuntimeError(
                    f"The shape of the 3D attn_mask is {attn_mask.shape}, but should be "
                    f"{(bsz * num_heads, tgt_len, src_len)}."
                )
        else:
            raise RuntimeError(f"attn_mask's dimension {attn_mask.dim()} is not supported")

    if bias_k is not None and bias_v is not None:
        if static_k is not None or static_v is not None:
            raise AssertionError("bias cannot be added to a static key or value.")
        k = torch.cat([k, bias_k.repeat(1, bsz, 1)])
        v = torch.cat([v, bias_v.repeat(1, bsz, 1)])
        if attn_mask is not None:
            attn_mask = F.pad(attn_mask, (0, 1))
        if key_padding_mask is not None:
            key_padding_mask = F.pad(key_padding_mask, (0, 1))
    elif bias_k is not None or bias_v is not None:
        raise AssertionError("bias_k and bias_v are set together or not at all")

    q = q.view(tgt_len, bsz * num_heads, head_dim).transpose(0, 1)
    if static_k is None:
        k = k.view(k.shape[0], bsz * num_heads, head_dim).transpose(0, 1)
    else:
        k = static_k
    if static_v is None:
        v = v.view(v.shape[0], bsz * num_heads, head_dim).transpose(0, 1)
    else:
        v = static_v
    if add_zero_attn:
        zeros = (bsz * num_heads, 1, head_dim)
        k = torch.cat([k, torch.zeros(zeros, dtype=k.dtype, device=k.device)], dim=1)
        v = torch.cat([v, torch.zeros(zeros, dtype=v.dtype, device=v.device)], dim=1)
        if attn_mask is not None:
            attn_mask = F.pad(attn_mask, (0, 1))
        if key_padding_mask is not None:
            key_padding_mask = F.pad(key_padding_mask, (0, 1))
    src_len = k.size(1)
    if key_padding_mask is not None:
        key_padding_mask = (
            key_padding_mask.view(bsz, 1, 1, src_len)
            .expand(-1, num_heads, -1, -1)
            .reshape(bsz * num_heads, 1, src_len)
        )
        attn_mask = key_padding_mask if attn_mask is None else attn_mask + key_padding_mask
    if not training:
        dropout_p = 0.0

    weights: torch.Tensor | None = None
    if attention is not None and attention.flash is not None and need_weights:
        raise ValueError(
            "this MultiheadAttention's attention formats run flash attention, which never forms "
            "the attention weights: call it with need_weights=False, as torch's own fast path "
            "requires, or leave the formats' flash unset"
        )
    if attention is not None and not attention._plain:
        if attn_mask is not None:
            attn_mask = (
                attn_mask.unsqueeze(0)
                if attn_mask.size(0) == 1
                else attn_mask.view(bsz, num_heads, -1, src_len)
            )
    if attention is not None and attention.flash is not None:
        out = _flash_attention(
            q.view(bsz, num_heads, tgt_len, head_dim),
            k.view(bsz, num_heads, src_len, head_dim),
            v.view(bsz, num_heads, src_len, head_dim),
            attention,
            attn_mask,
            dropout_p,
            is_causal and attn_mask is None,
            None,
            False,
        )
        out = out.permute(2, 0, 1, 3).reshape(bsz * tgt_len, embed_dim)
    elif attention is not None and not attention._plain:
        out, p = _attention(
            q.view(bsz, num_heads, tgt_len, head_dim),
            k.view(bsz, num_heads, src_len, head_dim),
            v.view(bsz, num_heads, src_len, head_dim),
            qk,
            attention.scores,
            attention.softmax,
            pv,
            attn_mask,
            dropout_p,
            is_causal and attn_mask is None,
            None,
            False,
        )
        out = out.permute(2, 0, 1, 3).reshape(bsz * tgt_len, embed_dim)
        if need_weights:
            weights = p.mean(dim=1) if average_attn_weights else p
    elif need_weights:  # PyTorch's own core, as multi_head_attention_forward computes it
        q_scaled = q * math.sqrt(1.0 / float(q.shape[-1]))
        if is_causal and attn_mask is None:
            raise AssertionError("FIXME: is_causal not implemented for need_weights")
        if attn_mask is not None:
            p = torch.baddbmm(attn_mask, q_scaled, k.transpose(-2, -1))
        else:
            p = torch.bmm(q_scaled, k.transpose(-2, -1))
        p = F.softmax(p, dim=-1)
        if dropout_p > 0.0:
            p = F.dropout(p, p=dropout_p)
        out = torch.bmm(p, v).transpose(0, 1).reshape(tgt_len * bsz, embed_dim)
        p = p.view(bsz, num_heads, tgt_len, src_len)
        weights = p.mean(dim=1) if average_attn_weights else p
    else:
        if attn_mask is not None:
            attn_mask = (
                attn_mask.unsqueeze(0)
                if attn_mask.size(0) == 1 and attn_mask.dim() == 3
                else attn_mask.view(bsz, num_heads, -1, src_len)
            )
        out = F.scaled_dot_product_attention(
            q.view(bsz, num_heads, tgt_len, head_dim),
            k.view(bsz, num_heads, src_len, head_dim),
            v.view(bsz, num_heads, src_len, head_dim),
            attn_mask,
            dropout_p,
            is_causal,
        )
        out = out.permute(2, 0, 1, 3).reshape(bsz * tgt_len, embed_dim)
    out = _linear(out, out_proj_weight, out_proj_bias, out_proj)
    out = out.view(tgt_len, bsz, out.size(1))
    if not is_batched:
        out = out.squeeze(1)
        if weights is not None:
            weights = weights.squeeze(0)
    return out, weights
