"""Regola comune ai messaggi delle guardie su import fra test e funzioni copiate (ADR 0018)."""

SHARED_HELPER_RULE = (
    "un helper usato da più moduli di test sta in un modulo comune senza prefisso `test_` "
    "(come tests/trade_paths.py) e da lì si importa"
)
