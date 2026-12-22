#Refractive Index Database (RIDB) Python API
import re, warnings
import yaml, difflib
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from importlib.resources import files as pkg_files, path
from typing import Any, Dict, Optional, Union

from .utils import c, e, h, convert_spectral, lorentzfunc

@dataclass
class Material:
    '''Class to handle material data from RIDB.'''
    path: Path                              # path to the YAML file
    
    # filled in after init
    metadata: Dict[str, Any] = field(init=False)
    rawdata: np.ndarray = field(init=False)

    def __post_init__(self):
        # Normalize/resolve the YAML path
        self.path = Path(self.path)
        if not self.path.suffix:
            # allow passing a stem; assume YAML
            self.path = self.path.with_suffix(".yaml")
        if not self.path.exists():
            raise FileNotFoundError(f"YAML not found: {self.path}")

        # Derive name from file stem if not provided
        self.name = self.path.stem

        # Load metadata and raw data
        self.metadata = self._get_metadata(self.path)
        self.rawdata = self._get_rawdata(self.path)

    @staticmethod
    def _get_metadata(yaml_path: Path):
        with yaml_path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    @staticmethod
    def _raw_path_for(yaml_path: Path) -> Path:
        """Replace .yaml/.yml with .npy in the same folder."""
        if yaml_path.suffix.lower() in {".yaml", ".yml"}:
            return yaml_path.with_suffix(".npy")
        # fallback if someone passed a weird extension
        return yaml_path.parent / (yaml_path.stem + ".npy")

    def _get_rawdata(self, yaml_path: Path) -> np.ndarray:
        npy_path = self._raw_path_for(yaml_path)
        if not npy_path.exists():
            raise FileNotFoundError(
                f"Raw data .npy not found next to YAML:\n  YAML: {yaml_path}\n  NPY : {npy_path}"
            )
        data = np.load(npy_path)
        # np.interp needs ascending x; files may be stored in either order (e.g. eV data)
        return data[np.argsort(data[:, 0], kind="stable")]
    
    def n(self, wvl: Union[np.ndarray, float, int], units: str = 'nm'):
        '''
        Get complex refractive index n+ik at specified wavelengths (in any order).
        Outside the measured range the nearest edge value is returned with a warning.
        '''
        wvl_conv = self.convert_to(np.atleast_1d(wvl), units)  # convert input to base units
        x = self.rawdata[:, 0]                                 # ascending, see _get_rawdata

        tol = 1e-5                                 # relative, absorbs float32/unit rounding
        if np.any((wvl_conv < x[0] * (1 - tol)) | (wvl_conv > x[-1] * (1 + tol))):
            lo, hi = np.sort(convert_spectral(x[[0, -1]], self._base_units(), units))
            warnings.warn(
                f"Material '{self.name}': requested values outside the measured range "
                f"{lo:.6g}-{hi:.6g} {units}; returning edge values there.",
                stacklevel=2,
            )

        n = np.interp(wvl_conv, x, self.rawdata[:, 1])
        k = np.interp(wvl_conv, x, self.rawdata[:, 2])

        return n + 1j*k

    def epsilon(self, wvl: Union[np.ndarray, float, int], units: str = 'nm'):
        '''
        Get complex permittivity (dielectric function) ε = (n+ik)^2 at specified wavelengths.
        '''
        n = self.n(wvl, units)
        return n**2
    
    def epsilon_lorentz(self, wvl: np.ndarray, units: str = 'nm'):
        '''
        Get complex permittivity (dielectric function) ε = (n+ik)^2 at specified wavelengths
        using Lorentzian fit parameters from metadata.
        '''
        if 'lorentz_params' not in self.metadata.get('data', {}):
            raise ValueError(f"Material '{self.name}' does not have Lorentzian fit parameters.")
        
        wvl_conv = convert_spectral(np.atleast_1d(wvl), units, '1/um')  # convert input to 1/um

        parameters = []
        for name, value in self.metadata['data']['lorentz_params']['lorentzians'].items():
            parameters.append(np.array(list(value)).flatten())
            
        p = np.concatenate(parameters)
        eps_inf = self.metadata['data']['lorentz_params']['eps_inf']
        
        return lorentzfunc(p, wvl_conv) + eps_inf  #calculate fitted epsilon
    
    def n_lorentz(self, wvl: np.ndarray, units: str = 'nm'):
        '''
        Get complex refractive index n+ik at specified wavelengths
        using Lorentzian fit parameters from metadata.
        '''
        eps = self.epsilon_lorentz(wvl, units)
        n = np.sqrt(eps)
        return n
    
    def _base_units(self) -> str:
        '''Units of the first column of the raw data, e.g. 'nm' or 'eV'.'''
        base_q = self.metadata['data']['columns'][0]     # first quantity (wavelength/freq/energy)
        return self.metadata['data']['units'][base_q]

    def convert_to(self, x, target_units: str):
        '''Convert input x (wavelength/frequency/energy) to the base units of the material data.'''
        return convert_spectral(x, target_units, self._base_units())
    
    def to_meep(self):
        '''Convert Lorentzian fit parameters to a Meep Medium object.'''
        #Try to import meep only when this function is called
        try:
            import meep as mp
        except ImportError:
            raise ImportError("meep library is not installed. Please install it to use this feature.")
        
        # Check if Lorentzian parameters are available
        if 'lorentz_params' not in self.metadata.get('data', {}):
            raise ValueError(f"Material '{self.name}' does not have Lorentzian fit parameters.")
        
        parameters = []
        for name, value in self.metadata['data']['lorentz_params']['lorentzians'].items():
            parameters.append(np.array(list(value)).flatten())
            
        p = np.concatenate(parameters)
        eps_inf = self.metadata['data']['lorentz_params']['eps_inf']
        
        num_lorentzians = len(p) // 3
        
        # Define a `Medium` class object using the optimal fitting parameters.
        E_susceptibilities = []

        for n in range(num_lorentzians):
            mymaterial_freq = p[3 * n + 1]
            mymaterial_gamma = p[3 * n + 2]

            if mymaterial_freq == 0:
                mymaterial_sigma = p[3 * n + 0]
                E_susceptibilities.append(
                    mp.DrudeSusceptibility(
                        frequency=1.0, gamma=mymaterial_gamma, sigma=mymaterial_sigma
                    )
                )
            else:
                mymaterial_sigma = p[3 * n + 0] / mymaterial_freq**2
                E_susceptibilities.append(
                    mp.LorentzianSusceptibility(
                        frequency=mymaterial_freq,
                        gamma=mymaterial_gamma,
                        sigma=mymaterial_sigma,
                    )
                )

        mymaterial = mp.Medium(epsilon=eps_inf, E_susceptibilities=E_susceptibilities)
        
        return mymaterial
    
    @property
    def models(self):
        '''Names of the stored dispersion models; the first one is the default.'''
        return list(self.metadata.get('data', {}).get('models') or {})

    def to_dispertorch(self, model: Optional[str] = None, dtype=None):
        '''
        Build a dispertorch DispersionModel of this material (wavelength input in nm).

        model: name from `self.models`, 'lorentz' for the Lorentzian fit used by Meep, or
               'tabulated' for the n,k table itself (linear interpolation in wavelength;
               raises outside the table). Default is the first stored model. Materials
               without one use the Lorentzian fit, with a warning.
        dtype: torch dtype of the coefficients (default float32).
        '''
        if model is None:
            if self.models:
                model = self.models[0]
            else:
                model = 'lorentz'
                fit_range = self.metadata.get('data', {}).get('lorentz_params', {}).get('range')
                warnings.warn(
                    f"Material '{self.name}' has no stored dispersion model; using its approximate "
                    f"Lorentzian fit (valid for {fit_range} nm). Use 'tabulated' for the n,k table.",
                    stacklevel=2,
                )

        if model == 'lorentz':
            spec = self._lorentz_spec()
        elif model == 'tabulated':
            spec = self._tabulated_spec()
        elif model in self.models:
            spec = self.metadata['data']['models'][model]['spec']
        else:
            raise ValueError(f"Material '{self.name}' has no model '{model}'. "
                             f"Available: {self.models + ['lorentz', 'tabulated']}")

        #Try to import dispertorch only when this function is called
        try:
            from dispertorch import Tabulated, from_spec   # Tabulated: added in 0.2.1
        except ImportError as err:
            raise ImportError("dispertorch >= 0.2.1 is required for this feature: "
                              "pip install git+https://github.com/RodionovSA/dispertorch.git") from err
        return from_spec(spec, dtype=dtype)

    def _tabulated_spec(self) -> Dict[str, Any]:
        '''The n,k table as a dispertorch spec (wavelength in nm, ascending).'''
        x, n, k = self.rawdata.astype(float).T
        wvl = convert_spectral(x, self._base_units(), 'nm')
        order = np.argsort(wvl)                    # eV data is descending in wavelength
        return {'model': 'Tabulated', 'wl': wvl[order].tolist(), 'n': n[order].tolist(),
                'k': k[order].tolist()}

    def _lorentz_spec(self) -> Dict[str, Any]:
        '''Lorentzian fit parameters (1/um units) as a dispertorch spec (eV units).'''
        params = self.metadata.get('data', {}).get('lorentz_params')
        if not params:
            raise ValueError(f"Material '{self.name}' does not have Lorentzian fit parameters.")

        to_eV = h * c / e * 1e6                    # E[eV] = to_eV * frequency[1/um]
        terms = [{'model': 'ConstantEps', 'eps_re': params['eps_inf']}]
        for A, freq, gamma in params['lorentzians'].values():
            if A == 0:                             # unused term
                continue
            if freq == 0:
                terms.append({'model': 'Drude', 'omega_p': A**0.5 * to_eV, 'gamma': gamma * to_eV})
            else:
                terms.append({'model': 'Lorentz', 'A': A * to_eV**2, 'omega_0': freq * to_eV,
                              'gamma': gamma * to_eV})
        return {'model': 'Composite', 'terms': terms}
    
    def __repr__(self) -> str:
        return f"Material({self.name!r})"   # shown in REPL, lists, etc.

    def __str__(self) -> str:
        return self.name                    # shown by print(obj)
        
class RIDB:
    def __init__(self, folder: Optional[Union[str, Path]] = None):
        if folder is None:
            # Resolve from the top-level package, not the subpackage:
            self.folder = pkg_files("ridb").joinpath("materials")
        else:
            self.folder = Path(folder)

        if not self.folder.exists():
            raise FileNotFoundError(f"RIDB materials folder not found: {self.folder}")
        
        self._recs = []
        self._by_name = {}
        self._by_file = {}
        self._build_index()

    def _build_index(self):
        self._recs.clear()
        for p in self.folder.glob("*.yaml"):
            try:
                meta = yaml.safe_load(p.read_text()) or {}
            except Exception:
                meta = {}
            rec = {
                "file": p.name,
                "path": str(p),
                "name": meta.get("name", "") or p.stem,
                "formula": meta.get("formula", "") or "",
                "source": meta.get("source", "") or "",
            }
            self._recs.append(rec)
        self._by_name = {r["name"]: r for r in self._recs}
        self._by_file = {r["file"]: r for r in self._recs}

    @property
    def materials(self):
        return sorted(r["name"] for r in self._recs)
    
    def get_material(self, name: str):
        if name in self.materials:
            return Material(self._by_name[name]["path"])
        else:
            raise ValueError(f"Material '{name}' not found in the database.")
        
    def find_materials(self, query: str, topk: int = 15):
        terms, filters = [], {}
        for tok in query.split():
            if ":" in tok:
                k, v = tok.split(":", 1)
                filters[k.lower()] = v.lower()
            else:
                terms.append(tok.lower())

        allowed = ("name", "formula", "source", "file")
        unknown = [k for k in filters if k not in allowed]
        if unknown:
            raise ValueError(f"Unknown filter(s) {unknown}; use one of {list(allowed)}.")

        def score(rec):
            fields = [rec["name"], 
                      rec["formula"], 
                      rec["source"], 
                      rec["file"]]
            txt = " | ".join(fields).lower()

            # hard filters
            for k, v in filters.items():
                if v not in rec[k].lower():
                    return -1.0

            sub = sum(t in txt for t in terms)

            # drop records where no term matches, even approximately (typos, word endings)
            if terms and not sub:
                words = re.findall(r"[a-z0-9]+", txt)
                if not any(difflib.get_close_matches(t, words, n=1, cutoff=0.7) for t in terms):
                    return -1.0

            fuzz = max(difflib.SequenceMatcher(None, " ".join(terms), f.lower()).ratio()
                       for f in fields) if terms else 0.0
            return sub*2 + fuzz

        scored = [(score(r), r) for r in self._recs]
        scored = [x for x in scored if x[0] >= 0]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [r["name"] for _, r in scored[:topk]]
    
    