"""
Utilidades de Quantization-Aware Training (QAT) orientadas a ESP32-S3 int8 (esp-ppq).

ESPDL_S3_INT8 utiliza cuantización simétrica [-128, 127] por tensor con escala
potencia de 2 (2^k). Este módulo:
  1. Fusiona Conv2d + BatchNorm2d en Conv2d con bias (igual que esp-ppq al exportar).
  2. Envuelve Conv2d, Linear y activaciones con fake-quantization (STE) por tensor
     y escala potencia de 2, manteniendo exportable el grafo estándar FP32 a ONNX.
"""

from __future__ import annotations

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


def _pot_scale(max_abs: torch.Tensor) -> torch.Tensor:
    """Escala potencia de 2 tal que max_abs <= 127 * scale."""
    clamped = max_abs.clamp(min=1e-8)
    return torch.pow(2.0, torch.ceil(torch.log2(clamped / 127.0)))


def fake_quant_pot_int8(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Cuantización simétrica int8 con escala potencia de 2 y STE."""
    q = torch.clamp(torch.round(x / scale), -128.0, 127.0)
    x_q = q * scale
    return x + (x_q - x).detach()


class FakeQuantAct(nn.Module):
    """Observador EMA de rango máximo absoluto + fake-quantization int8 PoT."""

    def __init__(self, momentum: float = 0.05):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("max_abs", torch.tensor(1.0))
        self.register_buffer("inicializado", torch.tensor(False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            cur_max = x.detach().abs().max().clamp(min=1e-8)
            if not self.inicializado:
                self.max_abs.copy_(cur_max)
                self.inicializado.fill_(True)
            else:
                self.max_abs.mul_(1.0 - self.momentum).add_(cur_max * self.momentum)
        scale = _pot_scale(self.max_abs)
        return fake_quant_pot_int8(x, scale)


class QATConv2d(nn.Module):
    """Conv2d con fake-quantization simétrica PoT en pesos y entrada."""

    def __init__(self, conv: nn.Conv2d, quant_input: bool = True):
        super().__init__()
        self.conv = conv
        self.act_in = FakeQuantAct() if quant_input else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_in is not None:
            x = self.act_in(x)
        w = self.conv.weight
        scale_w = _pot_scale(w.detach().abs().max())
        w_q = fake_quant_pot_int8(w, scale_w)
        return F.conv2d(
            x, w_q, self.conv.bias,
            stride=self.conv.stride, padding=self.conv.padding,
            dilation=self.conv.dilation, groups=self.conv.groups,
        )


class QATLinear(nn.Module):
    """Linear con fake-quantization simétrica PoT en pesos y entrada."""

    def __init__(self, linear: nn.Linear, quant_input: bool = True):
        super().__init__()
        self.linear = linear
        self.act_in = FakeQuantAct() if quant_input else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_in is not None:
            x = self.act_in(x)
        w = self.linear.weight
        scale_w = _pot_scale(w.detach().abs().max())
        w_q = fake_quant_pot_int8(w, scale_w)
        return F.linear(x, w_q, self.linear.bias)


def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Fusiona Conv2d + BatchNorm2d en un único Conv2d con bias."""
    fused = nn.Conv2d(
        conv.in_channels, conv.out_channels, conv.kernel_size,
        stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
        groups=conv.groups, bias=True,
    ).to(conv.weight.device, dtype=conv.weight.dtype)

    with torch.no_grad():
        inv_std = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        w = conv.weight * inv_std.reshape(-1, 1, 1, 1)
        b_conv = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
        b = (b_conv - bn.running_mean) * inv_std + bn.bias
        fused.weight.copy_(w)
        fused.bias.copy_(b)
    return fused


def _fusionar_bn_en_modulo(mod: nn.Module) -> None:
    """Reemplaza pares (Conv2d, BatchNorm2d) consecutivos dentro de nn.Sequential."""
    for child in mod.children():
        _fusionar_bn_en_modulo(child)

    if isinstance(mod, nn.Sequential):
        nuevas: list[nn.Module] = []
        i = 0
        items = list(mod.children())
        while i < len(items):
            if i + 1 < len(items) and isinstance(items[i], nn.Conv2d) and isinstance(items[i + 1], nn.BatchNorm2d):
                nuevas.append(_fold_conv_bn(items[i], items[i + 1]))
                i += 2
            else:
                nuevas.append(items[i])
                i += 1
        # Reemplazar manteniendo nombres numéricos de Sequential
        mod._modules.clear()
        for idx, m in enumerate(nuevas):
            mod.add_module(str(idx), m)


def preparar_qat(modelo: nn.Module) -> nn.Module:
    """Devuelve una copia del modelo con BN fusionado y wrappers QAT."""
    m = copy.deepcopy(modelo).eval()
    _fusionar_bn_en_modulo(m)

    def _envolver(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Conv2d):
                setattr(parent, name, QATConv2d(child, quant_input=True))
            elif isinstance(child, nn.Linear):
                setattr(parent, name, QATLinear(child, quant_input=True))
            else:
                _envolver(child)

    _envolver(m)
    return m


def exportar_desde_qat(modelo_qat: nn.Module) -> nn.Module:
    """Extrae un modelo FP32 estándar (sin wrappers QAT) listo para exportar a ONNX."""
    m = copy.deepcopy(modelo_qat).eval().cpu()

    def _desenvolver(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            if isinstance(child, QATConv2d):
                setattr(parent, name, child.conv)
            elif isinstance(child, QATLinear):
                setattr(parent, name, child.linear)
            else:
                _desenvolver(child)

    _desenvolver(m)
    return m
