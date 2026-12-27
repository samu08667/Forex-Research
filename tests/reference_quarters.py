"""Riferimento trimestrale sintetico per le tabelle dei Brier di boosting e MLP."""

from forex_prediction.brier import QuarterReport, TrainingSet

# Valori sintetici (inventati): confini e Brier non vengono dall'archivio.
QUARTERS_4 = [10_000, 20_000, 30_000, 40_000]  # confini dei quattro trimestri sintetici


def fake_reference(briers=(0.63001, 0.64002, 0.65003, 0.66004)):
    training = TrainingSet(n=10, counts=(5, 3, 2), pending=0)
    return [QuarterReport(start, 3, (1, 1, 1), training, b) for start, b in zip(QUARTERS_4, briers)]
