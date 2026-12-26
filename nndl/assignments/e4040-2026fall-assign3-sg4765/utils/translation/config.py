"""Fixed baseline and teacher-forcing experiment settings for Task 3."""
from dataclasses import asdict, dataclass, fields
import math

PAD, SOS, EOS, UNK = 0, 1, 2, 3
TUNABLE_FIELDS = ("teacher_forcing_ratio",)


@dataclass(frozen=True)
class RunConfig:
    width: int = 256
    num_layers: int = 1
    dropout: float = 0.0
    learning_rate: float = 0.003
    batch_size: int = 64
    epochs: int = 20
    seed: int = 42
    teacher_forcing_ratio: float = 1.0

    def __post_init__(self):
        for name in ("width", "num_layers", "batch_size", "epochs", "seed"):
            value = getattr(self, name)
            if type(value) is not int or (name != "seed" and value < 1):
                raise ValueError(f"{name} must be an integer" + (" > 0" if name != "seed" else ""))
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.teacher_forcing_ratio not in (0.0, 0.5, 1.0):
            raise ValueError("teacher_forcing_ratio must be 1.0, 0.5, or 0.0")
        if self.seed != 42:
            raise ValueError("Keep seed=42 fixed for this assignment")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
        return cls(**values)


BASELINE_CONFIG = RunConfig()


def changed_hyperparameters(config):
    return {name: {"baseline": getattr(BASELINE_CONFIG, name), "selected": getattr(config, name)}
            for name in TUNABLE_FIELDS if getattr(config, name) != getattr(BASELINE_CONFIG, name)}
