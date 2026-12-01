"""Compatibility imports for code that used the original module name."""

from .multitaper import MultitaperTokenizer

GatedTokenizer = MultitaperTokenizer
MultiKernelPatchEmbedding = MultitaperTokenizer

__all__ = ["GatedTokenizer", "MultiKernelPatchEmbedding"]
