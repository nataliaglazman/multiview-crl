"""GPU run. Score known synthetic controls, then freeze predictions on saved models."""
import torch
from pathlib import Path

import controls
import measure

if __name__ == "__main__":
    assert Path(measure.__file__).parent == Path(__file__).resolve().parent
    assert torch.cuda.is_available()
    controls.main()
    measure.main()
