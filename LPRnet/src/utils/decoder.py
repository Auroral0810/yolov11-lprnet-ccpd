"""
CTC 解码器：贪婪解码与 Beam Search 解码。

用法:
    from utils.decoder import CTCDecoder, decode_labels
    decoder = CTCDecoder(chars, blank_idx, mode='beam', beam_width=10)
    texts = decoder.decode(logits)  # logits: (B, T, C)
    labels = decode_labels(labels_flat, label_lengths, chars)
"""

from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch


class CTCDecoder:
    """CTC 解码：支持 greedy 与 beam search。"""

    def __init__(
        self,
        chars: List[str],
        blank_idx: int,
        mode: str = "beam",
        beam_width: int = 10,
    ):
        """
        Args:
            chars: 字符列表（不含 blank）
            blank_idx: blank 在 logits 最后一维的索引（通常为 num_classes - 1）
            mode: 'greedy' 或 'beam'
            beam_width: beam search 宽度，越大越准但越慢
        """
        assert mode in ("greedy", "beam"), f"mode 须为 'greedy' 或 'beam'，当前: {mode}"
        self.chars = chars
        self.blank_idx = blank_idx
        self.mode = mode
        self.beam_width = beam_width

    def decode(self, logits: torch.Tensor) -> List[str]:
        """
        Args:
            logits: (B, T, C)，float，可在 GPU/CPU
        Returns:
            texts: 长度为 B 的字符串列表
        """
        log_probs = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()

        if self.mode == "greedy":
            return self._greedy_batch(log_probs)
        return [self._beam_search_single(log_probs[b]) for b in range(log_probs.shape[0])]

    def _greedy_batch(self, log_probs: np.ndarray) -> List[str]:
        """log_probs: (B, T, C)"""
        pred = log_probs.argmax(axis=-1)
        texts = []
        for p in pred:
            text, last = [], -1
            for i in p:
                if i != last and i != self.blank_idx:
                    text.append(self.chars[i])
                last = i
            texts.append("".join(text))
        return texts

    def _beam_search_single(self, log_probs: np.ndarray) -> str:
        """Prefix beam search。log_probs: (T, C)。"""
        T, C = log_probs.shape
        blank = self.blank_idx
        NEG_INF = float("-inf")
        beam: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, NEG_INF)}

        for t in range(T):
            lp = log_probs[t]
            new_beam: Dict[Tuple[int, ...], Tuple[float, float]] = defaultdict(
                lambda: (NEG_INF, NEG_INF)
            )

            beam = dict(
                sorted(
                    beam.items(),
                    key=lambda x: np.logaddexp(x[1][0], x[1][1]),
                    reverse=True,
                )[: self.beam_width]
            )

            for prefix, (p_b, p_nb) in beam.items():
                p_total = np.logaddexp(p_b, p_nb)

                new_p_b, new_p_nb = new_beam[prefix]
                new_beam[prefix] = (
                    np.logaddexp(new_p_b, p_total + lp[blank]),
                    new_p_nb,
                )

                for c in range(C):
                    if c == blank:
                        continue
                    new_prefix = prefix + (c,)
                    cur_b, cur_nb = new_beam[new_prefix]
                    if prefix and prefix[-1] == c:
                        new_nb = np.logaddexp(cur_nb, p_b + lp[c])
                    else:
                        new_nb = np.logaddexp(cur_nb, p_total + lp[c])
                    new_beam[new_prefix] = (cur_b, new_nb)

            beam = dict(new_beam)

        best = max(beam, key=lambda p: np.logaddexp(beam[p][0], beam[p][1]))
        return "".join(self.chars[i] for i in best)


def decode_labels(
    labels_flat: torch.Tensor,
    label_lengths: torch.Tensor,
    chars: List[str],
) -> List[str]:
    """将 packed labels tensor 还原为字符串列表。"""
    ptr = 0
    texts = []
    for length in label_lengths:
        length = int(length)
        lbl = labels_flat[ptr : ptr + length].cpu().numpy()
        texts.append("".join(chars[i] for i in lbl))
        ptr += length
    return texts
