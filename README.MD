# RIDB - Refractive Index Database

A lightweight Python repository for storing and managing a custom refractive index database. 

## Features
- Custom refractive index database for deposited and measured with ellipsometry thin films
- Contains methods to search materials, get refractive index, get epsilon, and etc. 
- Contains Lorentz model parameters for FDTD
- Contains dispersion models (Tauc-Lorentz, Forouhi-Bloomer) for measured films, exported to [dispertorch](https://github.com/RodionovSA/dispertorch)

## Requirements
- Python
- numpy
- pyyaml

## Installation
Clone the repository and install dependencies:

    pip install 'git+https://github.com/RodionovSA/RIDB.git'

With dispertorch (needs Python 3.12+, installs torch):

    pip install 'ridb[dispertorch] @ git+https://github.com/RodionovSA/RIDB.git'

## Usage
    import numpy as np
    import yaml
    import matplotlib.pyplot as plt

    from ridb import Material, RIDB

    ridb = RIDB() #init the DB
    available_mat = ridb.find_materials('formula:TiO2 source:E-beam evaporation', topk=2)
    TiO2 = ridb.get_material(available_mat[0])

    wvl = np.linspace(400, 800, 41) #create array of wvl
    n_TiO2 = TiO2.n(wvl, units='nm') # interpolate complex refractive index

    plt.figure()
    plt.plot(wvl, n_TiO2.real)
    plt.show()

### Dispersion models
    import torch

    SiN = ridb.get_material('Si3N4_LPCVD_120226')
    SiN.models                          # ['forouhi_bloomer'], the first one is the default

    model = SiN.to_dispertorch()        # dispertorch model, wavelength in nm
    n, k = model.nk(torch.linspace(400, 800, 41))

    SiN.to_dispertorch('lorentz')       # Lorentzian fit, the same as in to_meep()
    SiN.to_dispertorch('tabulated')     # the n,k table itself, linearly interpolated

Materials without a stored model use the Lorentzian fit, with a warning. `'tabulated'` works
for every material, and raises an error outside the measured range.

### Adding a model
Save a fitted model with `dispertorch.to_spec(model)` and put the result under `spec`
in the material's YAML file:

    data:
      models:
        tauc_lorentz:                   # any name
          origin: fit of R and T spectra
          range: [400, 1000]            # nm
          max_error: 0.005              # largest |n+ik| difference from the n,k table
          spec: {model: Composite, terms: [...]}

The n,k table stays the reference data, and `lorentz_params` is still needed for `to_meep()`.

## Contact
Repository owner: Sergei Rodionov (adjust as needed).

For issues and feature requests, use GitHub Issues on the repository page.

---


