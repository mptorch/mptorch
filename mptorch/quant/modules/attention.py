"""``nn.MultiheadAttention`` in MPTorch arithmetic: :class:`QMultiheadAttention`.

Its formats are held in a :class:`QAttentionFormats`: one ``QAffineFormats``
for the in-projections, one for the output projection, and an
:class:`~mptorch.quant.AttentionFormats` for the attention core. The layer
subclasses PyTorch's ``nn.MultiheadAttention`` and adds a ``formats``
attribute, preserving all parameters and ``state_dict`` keys.
:func:`~mptorch.quant.convert_` replaces PyTorch attention modules with this
class.
"""

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

# A module reference rather than names: `attention` imports this package's
# Functions, and its names are read when a layer is built or runs.
from ..functional import attention as _attention
from .format import (
    QMatmulFormats,
    _reject_positional_formats_args,
    _resolve_affine_formats,
)


class QAttentionFormats(nn.Module):
    """Formats for :class:`QMultiheadAttention`: its projections and attention core.

    Subclasses ``nn.Module``, like :class:`~mptorch.quant.QAffineFormats`, so
    any stateful quantizer is registered in the parent model's ``state_dict``.
    Any slot left ``None`` uses standard PyTorch execution.

    Args:
        in_proj: Container for the input projections (packed or separate Q/K/V
            weights). ``None`` uses PyTorch ``F.linear``. Default: ``None``
        out_proj: Container for the output projection. ``None`` uses PyTorch
            ``F.linear``. Default: ``None``
        attention: Attention core formats, accepting an
            :class:`~mptorch.quant.AttentionFormats` or ``None``. Builds fresh
            matmul containers for the two core products so no two layers share
            state. ``None`` uses PyTorch's core. Default: ``None``
    """

    def __init__(
        self,
        in_proj: Any = None,
        out_proj: Any = None,
        attention: Any = None,
    ) -> None:
        super().__init__()
        if attention is not None and not isinstance(attention, _attention.AttentionFormats):
            raise TypeError(
                f"QAttentionFormats' attention is an AttentionFormats or None, "
                f"got {type(attention).__name__}"
            )
        self.in_proj = None if in_proj is None else _resolve_affine_formats(in_proj, "affine")
        self.out_proj = None if out_proj is None else _resolve_affine_formats(out_proj, "affine")
        self.attention = attention
        self.qk: QMatmulFormats | None = None
        self.pv: QMatmulFormats | None = None
        if attention is not None:
            self.qk = None if attention.qk is None else attention.qk.matmul()
            self.pv = None if attention.pv is None else attention.pv.matmul()

    @property
    def _plain(self) -> bool:
        """Whether every part is PyTorch's."""
        return (
            self.in_proj is None
            and self.out_proj is None
            and (self.attention is None or self.attention._plain)
        )


@dataclass(frozen=True)
class MultiheadAttentionFormats:
    """Recipe-resolved formats for an ``nn.MultiheadAttention`` layer.

    Held by conversion report rows; :meth:`container` builds a fresh
    :class:`QAttentionFormats` for a layer instance.

    Args:
        in_proj: Formats for the input projections, accepting a
            :class:`~mptorch.quant.GemmFormats` or ``None`` (resolved from the
            ``linear`` kind at the module's name).
        out_proj: Formats for the output projection, accepting a
            :class:`~mptorch.quant.GemmFormats` or ``None`` (resolved from the
            ``linear`` kind at ``out_proj``).
        attention: Formats for the attention core, accepting an
            :class:`~mptorch.quant.AttentionFormats` or ``None`` (resolved from
            the ``attention`` kind at the module's name).
    """

    in_proj: Any
    out_proj: Any
    attention: Any

    def label(self) -> str:
        """A one-line summary, for reports."""
        parts = (
            f"{name} [{'torch' if value is None else value.label()}]"
            for name, value in (
                ("in_proj", self.in_proj),
                ("out_proj", self.out_proj),
                ("attention", self.attention),
            )
        )
        return "; ".join(parts)

    def container(self) -> QAttentionFormats:
        """A new container for one layer."""
        return QAttentionFormats(
            None if self.in_proj is None else self.in_proj.affine(),
            None if self.out_proj is None else self.out_proj.affine(),
            self.attention,
        )


class QMultiheadAttention(nn.MultiheadAttention):
    """Quantized :class:`torch.nn.MultiheadAttention` configured by ``formats``.

    Forwards all positional and keyword constructor arguments to
    :class:`torch.nn.MultiheadAttention`, preserving all parameters so a
    pretrained ``state_dict`` loads directly. In the forward pass, each
    projection runs via ``formats.in_proj`` or ``formats.out_proj``, and the
    core runs the steps of :func:`~mptorch.quant.qattention` over
    ``formats.attention`` with scale ``1 / sqrt(head_dim)``. Any unset part
    uses standard PyTorch. When ``formats`` is ``None`` or all parts are
    ``None``, the forward pass falls back to PyTorch's full implementation,
    including its fast path.

    With ``formats.attention`` set, two details differ from PyTorch's
    ``need_weights=True`` path beyond arithmetic. First, scores are computed as
    the query-key product multiplied by the scale (matching
    :func:`~mptorch.quant.qattention`), whereas PyTorch scales queries first.
    Second, a query whose keys are all masked outputs zeros before the output
    projection (matching PyTorch's SDPA path), whereas PyTorch's
    ``need_weights=True`` path yields NaN.

    Args:
        *args: Positional arguments forwarded to
            :class:`torch.nn.MultiheadAttention`.
        formats: Attention format container (:class:`QAttentionFormats` or
            ``None``). ``None`` falls back to standard PyTorch. Default:
            ``None``
        **kwargs: Keyword arguments forwarded to
            :class:`torch.nn.MultiheadAttention`.

    Example::

        >>> import torch
        >>> from mptorch import BinaryK
        >>> from mptorch.quant import AttentionFormats, QAttentionFormats, QMultiheadAttention
        >>> fmts = QAttentionFormats(attention=AttentionFormats.uniform(BinaryK(16, 11)))
        >>> attn = QMultiheadAttention(embed_dim=16, num_heads=4, batch_first=True, formats=fmts)
        >>> x = torch.randn(2, 5, 16)
        >>> out, weights = attn(x, x, x)
        >>> out.shape, weights.shape
        (torch.Size([2, 5, 16]), torch.Size([2, 5, 5]))
    """

    #: ``mptorch.quant.simulate`` passes through every call made inside this
    #: layer: the layer already runs in mptorch's arithmetic.
    _mptorch_owned = True

    #: The kinds :meth:`_formats_from` reads, for ``convert_``'s ``kinds=``.
    _formats_kinds = ("linear", "attention")

    def __init__(self, *args: Any, formats: QAttentionFormats | None = None, **kwargs: Any):
        _reject_positional_formats_args(type(self).__name__, args)
        super().__init__(*args, **kwargs)
        self.formats = formats

    @classmethod
    def _formats_from(
        cls, recipe: Any, name: str, module: nn.Module, kinds: Any = None
    ) -> MultiheadAttentionFormats | None:
        """What ``recipe`` gives the ``nn.MultiheadAttention`` ``module``, named
        ``name``, or ``None`` for nothing: the ``linear`` kind at its name and
        at its ``out_proj``'s, the ``attention`` kind at its name, each only
        if ``kinds`` (``None`` for all) has it. ``convert_`` and
        ``simulate`` both resolve a module through this."""

        def get(kind: str, at: str, m: nn.Module) -> Any:
            return recipe.resolve(at, m, kind) if kinds is None or kind in kinds else None

        out = module.get_submodule("out_proj")
        parts = MultiheadAttentionFormats(
            get("linear", name, module),
            get("linear", f"{name}.out_proj" if name else "out_proj", out),
            get("attention", name, module),
        )
        if parts.in_proj is None and parts.out_proj is None and parts.attention is None:
            return None
        for part, gf in (("in_proj", parts.in_proj), ("out_proj", parts.out_proj)):
            if gf is not None and gf.palette:
                raise ValueError(
                    f"the recipe gives the {part} of the nn.MultiheadAttention at "
                    f"{name or '(the model)'!r} a palette fwd_mac: its in-projection packs the "
                    "query's, the key's and the value's into one product, whose width a map of "
                    "output neurons does not follow. Give its projections a single format"
                )
        return parts

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        need_weights: bool = True,
        attn_mask: torch.Tensor | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute multi-head attention using ``formats``, or PyTorch when unset."""
        f = self.formats
        if f is None or f._plain:
            return super().forward(
                query,
                key,
                value,
                key_padding_mask,
                need_weights,
                attn_mask,
                average_attn_weights,
                is_causal,
            )
        with torch._C.DisableTorchFunction():  # the layer, not the calls it makes
            if query.is_nested or key.is_nested or value.is_nested:
                raise TypeError(
                    "QMultiheadAttention was given a NestedTensor, which only torch's fast path "
                    "takes: pad the sequences to one length and pass a key_padding_mask"
                )
            is_batched = query.dim() == 3
            key_padding_mask = F._canonical_mask(
                mask=key_padding_mask,
                mask_name="key_padding_mask",
                other_type=F._none_or_dtype(attn_mask),
                other_name="attn_mask",
                target_type=query.dtype,
            )
            attn_mask = F._canonical_mask(
                mask=attn_mask,
                mask_name="attn_mask",
                other_type=None,
                other_name="",
                target_type=query.dtype,
                check_other=False,
            )
            if self.batch_first and is_batched:
                # transposed so that `query is key is value` still holds where it did
                if key is value:
                    if query is key:
                        query = key = value = query.transpose(1, 0)
                    else:
                        query, key = (x.transpose(1, 0) for x in (query, key))
                        value = key
                else:
                    query, key, value = (x.transpose(1, 0) for x in (query, key, value))
            separate = not self._qkv_same_embed_dim
            out, weights = _attention._qmha_forward(
                query,
                key,
                value,
                self.embed_dim,
                self.num_heads,
                self.in_proj_weight,
                self.in_proj_bias,
                self.bias_k,
                self.bias_v,
                self.add_zero_attn,
                self.dropout,
                self.out_proj.weight,
                self.out_proj.bias,
                training=self.training,
                key_padding_mask=key_padding_mask,
                need_weights=need_weights,
                attn_mask=attn_mask,
                use_separate_proj_weight=separate,
                q_proj_weight=self.q_proj_weight if separate else None,
                k_proj_weight=self.k_proj_weight if separate else None,
                v_proj_weight=self.v_proj_weight if separate else None,
                average_attn_weights=average_attn_weights,
                is_causal=is_causal,
                in_proj=f.in_proj,
                out_proj=f.out_proj,
                attention=f.attention,
                qk=f.qk,
                pv=f.pv,
            )
            if self.batch_first and is_batched:
                out = out.transpose(1, 0)
            return out, weights
