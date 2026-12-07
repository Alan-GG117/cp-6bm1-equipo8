"""Limpieza y tokenización compartida (contrato algorítmico inmutable V1/V2/V3).

Regla única: tras ``.lower()``, todo carácter que no sea una letra ASCII
``[a-z]`` (puntuación, dígitos, saltos de línea, caracteres no ASCII) se
sustituye por un espacio; después se divide con ``.split()`` y se filtran
stopwords.
"""

from __future__ import annotations

from src.common.stopwords import STOPWORDS

# Tabla de 256 bytes: a-z se conservan, cualquier otro byte -> espacio.
_KEEP = frozenset(range(ord("a"), ord("z") + 1))
_BYTE_TABLE: bytes = bytes(b if b in _KEEP else ord(" ") for b in range(256))


def clean_text(text: str) -> str:
    """Devuelve el texto en minúsculas con solo ``[a-z]`` y espacios.

    Los caracteres no ASCII se codifican como ``?`` (1 por punto de código) y
    luego se convierten en espacio junto con la puntuación y los números.
    """
    return (
        text.lower()
        .encode("ascii", "replace")
        .translate(_BYTE_TABLE)
        .decode("ascii")
    )


def tokenize(text: str, stopwords: frozenset[str] = STOPWORDS) -> list[str]:
    """Limpia, divide con ``.split()`` y elimina stopwords de un documento."""
    return [tok for tok in clean_text(text).split() if tok not in stopwords]
