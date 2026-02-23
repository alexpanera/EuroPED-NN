# EuroPED-NN

Uncertainty-aware neural-network surrogate of the EuroPED plasma pedestal model.

EuroPED-NN reproduces EuroPED outputs with fast inference and provides uncertainty estimates (epistemic and aleatoric) for each predicted quantity.

Paper: [A. Panera Alvarez et al., *Plasma Phys. Control. Fusion* **66** (2024) 095012](https://iopscience.iop.org/article/10.1088/1361-6587/ad6707)

## Repository contents

- `EuroPED-NN.py`: model architecture, normalization utilities, and inference functions.
- `EuroPED_NN_OOD_14_dec.h5`: pretrained model weights.
- `COPYING`, `COPYING.LESSER`, `License_notices`: LGPL-3.0 licensing files.
- `24-12-17-EuroPED-NN-copyright-disclaimer_layout_DIFFER.pdf`: copyright disclaimer.

## Model summary

- Method: Bayesian Neural Network with Noise Contrastive Prior (BNN-NCP).
- Inputs (9):
  - `ip` plasma current [MA]
  - `bt` toroidal magnetic field [T]
  - `delta` triangularity [-]
  - `rmag` major radius [m]
  - `rminor` minor radius [m]
  - `kappa` elongation [-]
  - `ptot` injected auxiliary heating power [MW]
  - `nesep` separatrix electron density [10^19 m^-3]
  - `zeff` effective charge [-]
- Derived internal variables:
  - `mu = (mu0 / (2*pi)) * 1e6 * ip / (bt * rminor)`
  - `eps = rminor / rmag`
- Outputs (3 targets, each with uncertainty decomposition):
  - `width` pedestal width (Delta, in normalized flux units)
  - `teped` electron pedestal temperature [keV]
  - `neped` electron pedestal density [10^19 m^-3]
  - `*_epi`: epistemic uncertainty estimate (model uncertainty, 1-sigma)
  - `*_alea`: aleatoric uncertainty estimate (data uncertainty, 1-sigma)

## Requirements

Tested with:

- Python 3.10.11
- TensorFlow 2.15.0

Also required by the script:

- NumPy
- TensorFlow Probability

Example installation:

```bash
pip install numpy tensorflow==2.15.0 tensorflow-probability
```

## Quick start

```python
import numpy as np
import importlib.util

spec = importlib.util.spec_from_file_location("europed_nn", "EuroPED-NN.py")
europed_nn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(europed_nn)

model = europed_nn.create_model()
model.load_weights("EuroPED_NN_OOD_14_dec.h5")

width, width_epi, width_alea, teped, teped_epi, teped_alea, neped, neped_epi, neped_alea = europed_nn.evaluate_model(
    model,
    np.array([1.98]),  # ip [MA]
    np.array([2.1]),   # bt [T]
    np.array([0.18]),  # delta [-]
    np.array([2.8]),   # rmag [m]
    np.array([0.92]),  # rminor [m]
    np.array([1.6]),   # kappa [-]
    np.array([11.6]),  # ptot [MW]
    np.array([3.4]),   # nesep [1e19 m^-3]
    np.array([1.13])   # zeff [-]
)
```

## Uncertainty interpretation

- `*_epi` (epistemic): grows in extrapolation/out-of-distribution regions; use it as a confidence indicator for model validity.
- `*_alea` (aleatoric): captures intrinsic data/model-output variability.

The associated paper reports that these uncertainty channels are useful to identify out-of-distribution behavior and to assess reliability when applying the surrogate beyond dense training regions.

## Citation

If you use this model, cite:

```text
A. Panera Alvarez et al 2024 Plasma Phys. Control. Fusion 66 095012
https://doi.org/10.1088/1361-6587/ad6707
```

## License

EuroPED-NN is licensed under **LGPL-3.0-or-later**.
See `COPYING`, `COPYING.LESSER`, and `License_notices` for full terms.
