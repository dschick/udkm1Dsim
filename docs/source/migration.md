# Migration from 2.4 to 3.0

Version 3.0 completes a restructuring, which started with version 2.5:
the parameter groups of the layers (2.5), the magnetization of atoms and layers and the magnetization simulations (2.6),
and the optical properties of the layers, the scattering simulations, and the results of all simulations (3.0).
Hence, scripts written for version 2.4 or earlier have to be adapted.
This page lists the changes from 2.4 to 3.0 in the order in which they are usually met in a script, each with the former and the new syntax.
Scripts written for 2.5 or 2.6 already follow parts of it.
The {doc}`changelog` lists all changes in detail.

Most of the removed syntax raises an error, which names its replacement, e.g. a misspelled or removed keyword argument raises a `TypeError` with "did you mean ...?".
Hence, a script is best migrated by running it and fixing one error after the other.

:::{important}
Many results change since 2.4 by bug fixes, e.g. of the `LLB`, the heat diffusion at the boundaries, the multilayer absorption of $s$-polarized light, the damping of `PhononNum`, and the Cromer-Mann form factors, see the section "Changed results" below.
All hashes of the cached results change, so that they are recalculated once.
The former `.npz` cache files are no longer read and can be deleted.
:::

## Structures

### Parameter groups of the layers (2.5)

The properties of a layer are organized in the parameter groups `structural`, `thermal`, `elastic`, `optical`, `magnetic`, and `lattice` for a `UnitCell`.
They are given as group or dict, which are copied on assignment and can be reused for several layers:

```python
# 2.4
prop_SRO = {}
prop_SRO["a_axis"] = 3.905 * u.angstrom
prop_SRO["b_axis"] = 3.905 * u.angstrom
prop_SRO["sound_vel"] = 6.312 * u.nm / u.ps
prop_SRO["opt_ref_index"] = 2.44 + 4.32j
prop_SRO["therm_cond"] = 5.72 * u.W / (u.m * u.K)
prop_SRO["lin_therm_exp"] = 1.03e-5
prop_SRO["heat_capacity"] = "455.2 + 0.112*T - 2.1935e6/T**2"
SRO = ud.UnitCell("SRO", "Strontium Ruthenate", 3.94897 * u.angstrom, **prop_SRO)

# 3.0
SRO = ud.UnitCell(
    "SRO", "Strontium Ruthenate",
    lattice=ud.LatticeParameters(
        c_axis=3.94897 * u.angstrom, a_axis=3.905 * u.angstrom, b_axis=3.905 * u.angstrom
    ),
    thermal=ud.ThermalParameters(
        therm_cond=5.72 * u.W / (u.m * u.K),
        lin_therm_exp=1.03e-5 / u.K,
        heat_capacity="455.2 + 0.112*T - 2.1935e6/T**2",
    ),
    elastic=ud.ElasticParameters(sound_vel=6.312 * u.nm / u.ps),
    optical=ud.OpticalParameters(dielectric=ud.Dispersion.from_ref_index(2.44 + 4.32j)),
)
```

The former keyword arguments, e.g. `**prop_SRO`, are still accepted, apart from the removed optical ones, see below.
The parameters are accessed by their group, e.g. `SRO.thermal.therm_cond`, or by the shortcuts of the layer, e.g. `SRO.therm_cond`.
A group can be replaced after the creation of the layer, e.g. `SRO.elastic = {"sound_vel": 6 * u.nm / u.ps}`, which updates all depending parameters, e.g. the spring constant.
The {doc}`structure example <examples/basics/structure>` shows all ways to give the parameters, and all other examples define their layers by parameter groups.

Besides:

- Unknown or misspelled keyword arguments raise a `TypeError` with the closest known name, e.g. "did you mean 'deb_wal_fac'?", instead of being ignored silently.
- Derived parameters cannot be set: the `spring_const` of a layer, the `density` of a `UnitCell` with atoms, which is given by their mass and its volume, the `num_sub_systems`, which follows from the thermal parameters, and the `mass` of an atom.
- The `a_axis` and `b_axis` of a `UnitCell` default to its `c_axis`.
- A parameter is a `Parameter` object, which shows its symbol, value, and unit, e.g. `c_e(T_e) = 0.027·T_e J/K/kg`; the labels of the sub-systems are given by `sub_system_labels`, e.g. `["e", "p"]`.
- `Layer.mag_moment` is given in (A m²) instead of Bohr magnetons, and `Layer.get_property_dict()` returns the `Parameter` objects.

### Magnetization of atoms and layers (2.6)

The magnetization of atoms and layers is a `VectorParameter`, given as cartesian components, as dict of polar or cartesian components, or as `VectorParameter`.
The polar shortcuts `mag_amplitude`, `mag_phi`, and `mag_gamma` of atoms are removed:

```python
# 2.4
Fe = ud.Atom("Fe", mag_amplitude=1, mag_phi=90 * u.deg, mag_gamma=90 * u.deg)
phi = layer.magnetization["phi"]

# 3.0
Fe = ud.Atom("Fe", magnetization={"r": 1, "phi": 90 * u.deg, "gamma": 90 * u.deg})
Fe = ud.Atom("Fe", magnetization=(0, 1, 0))  # the same in cartesian components
r, phi, gamma = layer.magnetic.magnetization.polar
```

`layer.magnetization` and `atom.magnetization` return the cartesian components.
A dict changes only the given components, e.g. `atom.magnetization = {"r": 0.5}` keeps the angles.
In 3.0, the magnetization of a layer is its own input, see `AmorphousLayer` below, and a layer can have several magnetic sublattices, see the {doc}`LLB example <examples/magnetization/LLB>` for a simple antiferromagnet and the {doc}`eLLB example <examples/magnetization/eLLB>` for the ferrimagnet GdFeCo.

### Properties instead of argument-free getters

The argument-free getters of `Structure` and `UnitCell` are read-only properties, which always return the distances as Quantities:

| 2.4 | 3.0 |
|---|---|
| `S.get_number_of_sub_structures()` | `S.num_sub_structures` |
| `S.get_number_of_layers()` | `S.num_layers` |
| `S.get_number_of_unique_layers()` | `S.num_unique_layers` |
| `S.get_unique_layers()` | `S.unique_layers` |
| `S.get_layer_vectors()` | `S.layer_vectors` |
| `S.get_all_positions_per_unique_layer()` | `S.positions_per_unique_layer` |
| `S.get_distances_of_layers()` | `S.layer_distances` |
| `S.get_distances_of_interfaces()` | `S.interface_distances` |
| `uc.get_atom_ids()` | `uc.atom_ids` |

Getters with arguments are kept, e.g. `S.get_layer_property_vector("c_axis")`, see the {doc}`structure example <examples/basics/structure>`.

### Optical properties by the dielectric tensor

The optical properties of a layer are given only by its `dielectric`, from which the refractive index and the optical penetration depth follow for any wavelength.
The former keyword arguments `opt_ref_index`, `opt_pen_depth`, and `opt_ref_index_per_strain` of the layers raise an error, while the `dielectric` can also be given as keyword argument, e.g. `dielectric=ud.Dispersion.from_ref_index(2.44 + 4.32j)`:

```python
# 2.4
SRO = ud.UnitCell("SRO", "Strontium Ruthenate", c_SRO, opt_ref_index=2.44 + 4.32j, ...)
Cr = ud.AmorphousLayer("Cr", "Cr", 40 * u.nm, 7.14 * u.g / u.cm**3, opt_pen_depth=10 * u.nm, ...)

# 3.0
SRO = ud.UnitCell(
    "SRO", "Strontium Ruthenate", c_SRO,
    optical=ud.OpticalParameters(dielectric=ud.Dispersion.from_ref_index(2.44 + 4.32j)), ...
)
Cr = ud.Layer(
    "Cr", "Cr",
    optical=ud.OpticalParameters(dielectric=ud.Dispersion.from_opt_pen_depth(10 * u.nm)), ...
)
```

A `Dispersion` can also be read from a file, e.g. `Dispersion.from_file("Cr.nk")`, or from [refractiveindex.info](https://refractiveindex.info) by `Dispersion.from_refractiveindex()`.
A `Dielectric` adds a gyrotropic part `eps_mag`, a magnetic linear dichroism `eps_mld`, Euler angles for anisotropic crystals, and a `strain_model`, which replaces the `opt_ref_index_per_strain`, see the {doc}`example of the dielectric tensor <examples/basics/dielectric>` and the {doc}`example of anisotropic layers <examples/optics/anisotropic_layers>`.

### `AmorphousLayer` is removed

An `AmorphousLayer` only carried its atom for the form factors.
In 3.0, such a layer is a plain `Layer` with the `molar_mass` of its atoms, its dielectric from their form factors, and its own magnetization:

```python
# 2.4
Fe = ud.Atom("Fe", mag_amplitude=1, mag_phi=90 * u.deg, mag_gamma=90 * u.deg)
layer_Fe = ud.AmorphousLayer(
    "Fe", "Fe amorphous", 10 * u.nm, 7.874 * u.g / u.cm**3,
    atom=Fe, opt_ref_index=2.92 + 3.35j,
)

# 3.0
Fe = ud.Atom("Fe")
layer_Fe = ud.Layer(
    "Fe", "Fe",
    structural=ud.StructuralParameters(
        thickness=10 * u.nm, density=7.874 * u.g / u.cm**3, molar_mass=55.845 * u.g / u.mol
    ),
    optical=ud.OpticalParameters(
        dielectric=ud.Dielectric.from_atoms(Fe, fallback=ud.Dispersion.from_ref_index(2.92 + 3.35j))
    ),
    magnetic=ud.MagneticParameters(magnetization=(0, 1, 0)),
)
```

The `fallback` is used outside of the energy range of the tabulated form factors, here in the optical range.
Several atoms are given with their number fractions, e.g. `Dielectric.from_atoms([(Fe, 2), (O, 3)])`.
The {doc}`structure example <examples/basics/structure>` starts with such layers, and the {doc}`resonant magnetic X-ray example <examples/xray_scattering/resonant_magnetic_xray>` uses them for magnetic scattering.

### Angles as Quantities

All angles of the inputs must be pint Quantities with an angular unit, e.g. the angles of a polar magnetization, the `theta` and `azimuth` of the scattering simulations and the excitation, and the `euler_angles` of a `Dielectric`.
Bare numbers, which 2.6 took in deg for a polar magnetization, raise a `TypeError`, as they are ambiguous between deg and rad:

```python
# 2.6
magnetization = {"r": 1, "phi": 90, "gamma": 0}

# 3.0
magnetization = {"r": 1, "phi": 90 * u.deg, "gamma": 0 * u.deg}
```

Plain numeric arrays stay in rad, e.g. the polar magnetization maps and their polar results.
The {doc}`getting started <getting_started>` page describes the conventions of the angles.

### Magnetic parameters

- The `gyromagnetic_ratio` includes its negative sign; a positive value raises an error.
- The `mag_saturation` is the value at 0 K for all magnetization models; `MagneticParameters.mag_saturation_at_zero()` converts a value measured at room temperature.
- The atomic magnetic moment `mag_moment` is derived from the saturation magnetization, the `concentration`, and the number density of the layer, unless it is given.
- `mag_saturation_at_zero()` and the derived `mag_moment` are used in the {doc}`LLB <examples/magnetization/LLB>` and {doc}`eLLB <examples/magnetization/eLLB>` examples.
- New parameters cover the `LLG` and `iLLG`, e.g. `gilbert_damping`, `inertial_time`, and `magnetoelastic_coupling`, and magnetic sublattices with one value per sublattice and the exchange matrix `mf_exch_coupling`.

## Results

All `get_*()` methods of the simulations, and the `homogeneous_*()` and `inhomogeneous_*()` methods of the scattering simulations, return a `Result` instead of a tuple of arrays.
A `Result` cannot be unpacked, but its entries are accessed by name:

```python
# 2.4
temp_map, delta_temp_map = h.get_temp_map(delays, 300 * u.K)
strain_map = p.get_strain_map(delays, temp_map, delta_temp_map)
plt.plot(distances.to("nm").magnitude, temp_map[101, :])

# 3.0
res_temp = h.get_temp_map(delays, 300 * u.K)
res_strain = p.get_strain_map(delays, res_temp)
plt.plot(res_temp.quantity("distances", "nm"), res_temp.temp_map[101, :])
```

- A `Result` holds its data, its coordinates, e.g. `delays` and `distances`, their units, and the metadata of the simulation, i.e. the sample structure, the parameters, and the version.
- A `Result` is passed on to the following simulation as a whole, which takes the maps and coordinates it needs, e.g. `get_strain_map(delays, res_temp)`.
- The entries have descriptive names and short aliases, e.g. `res.reflectivity` or `res.R`, see `res.aliases`.
- `res.save("file.h5")` and `Result.load("file.h5")` keep results as HDF5 files, and `res.to_xarray()` converts them for xarray.
- The `calc_*()` twins return the plain arrays without cache and metadata, e.g. `h.calc_temp_map(...)` for fits.

The {doc}`example of the simulations and their results <examples/basics/simulations_and_results>` explains the `Result`, its HDF5 files, and the passing on of results, and lists all entries and aliases.

## Heat

The excitation key `multilayer_absorption` is replaced by `absorption`, which is any multilayer formalism, by default `Parratt`, or `"lambert_beer"`:

```python
# 2.4
h.excitation = {..., "multilayer_absorption": False}

# 3.0
h.excitation = {..., "absorption": "lambert_beer"}
h.excitation = {..., "absorption": ud.Elzo}  # e.g. for magnetic layers
```

- `get_multilayers_absorption_profile()` is replaced by `get_absorption_from_multilayer()`, which returns only the absorption profile, and `get_Lambert_Beer_absorption_profile()` is renamed to `get_absorption_from_lambert_beer()`.
- The `backside` is a key of the excitation per pulse instead of an argument of these methods.
- The polarization `s` and `p` is stored as `sigma` and `pi`, while the former names are still accepted.
- Unknown keys of the excitation and the boundary conditions raise a `TypeError`.

The {doc}`example of the excitation <examples/heat/excitation_NTM>` shows the multilayer absorption, several pulses, and the spectral bandwidth of the pump.

## Phonons

- The `phonon_damping` of `PhononNum` is a dashpot in (kg/s) between neighbouring layers instead of a damping of each layer, so that former values have to be adapted.
- `PhononAna.solve_eigenproblem()` is replaced by `get_eigenproblem()` and `calc_eigenproblem()`, and `get_energy_per_eigenmode()` takes the result of `get_strain_map()`.
- The default absolute tolerance `atol` of `PhononNum` is 1 pm instead of 1 µm.
- The backside of `PhononAna` is free instead of clamped, as for `PhononNum`.

The {doc}`strain pulse example <examples/phonons/strain_pulses>` passes the results of `Heat` on to both phonon simulations.

## Magnetization

Besides the `LLB`, the magnetization simulations comprise the `LLG` and the inertial `iLLG` (2.6).
Their inputs and maps are given in cartesian coordinates, as the magnetization of the layers, and the external field is a magnetic field $\mathbf{B}$ in (T):

```python
# 2.4
init_mag = np.array([1.0, 0, 0])  # (amplitude, phi, gamma) in rad
magnetization_map = llb.get_magnetization_map(
    delays, temp_map=temp_map, init_mag=init_mag, H_ext=np.array([0, 0.05, 1])
)
magnetization_map_xyz = ud.helpers.convert_polar_to_cartesian(magnetization_map)

# 3.0
res_mag = llb.get_magnetization_map(
    delays, temp_map=res_temp, init_magnetization=(0, 0, 1), B_ext=(0, 0.05, 1) * u.T
)
res_mag.magnetization_map  # (x, y, z)
```

- `init_magnetization` is also accepted as dict of polar components or as `VectorParameter`, and the result of `get_equilibrium_magnetization()`; without it, the `LLB` starts in the mean-field equilibrium of the initial temperature along the magnetization of the layers.
- `polar=True` gives the former polar maps as separate entries `amplitude`, `phi`, and `gamma` with the angles in rad, e.g. `res.quantity("phi", "deg")`.
- `get_mean_field_mag_map()` belongs to all magnetization simulations and takes the result of `get_temp_map()` and its `temp_sub_system`.
- The static methods of the `LLB`, e.g. `LLB.calc_Brillouin()`, moved to `simulations.solvers.mean_field` and `simulations.solvers.magnetization_scipy`.
- The default integrator is `LSODA` instead of `RK45`.
- A custom `Magnetization` simulation returns cartesian maps from `calc_magnetization_map()`, see the {doc}`resonant magnetic X-ray example <examples/xray_scattering/resonant_magnetic_xray>`.

The former single LLB example is replaced by the examples of the {doc}`LLG <examples/magnetization/LLG>`, the {doc}`iLLG <examples/magnetization/iLLG>`, the {doc}`LLB <examples/magnetization/LLB>`, and the {doc}`eLLB <examples/magnetization/eLLB>`.

## Scattering

### New names

The module `simulations.xrays` is replaced by the package `simulations.scattering`, and the simulations are named by their formalism:

| 2.4 | 3.0 |
|---|---|
| `ud.XrayDynMag` | `ud.Elzo`, or `Parratt`, `Stepanov`, `BerremanElzo`, `BerremanStepanov` |
| `ud.Xray` (base class) | `ud.Scattering` |
| `homogeneous_reflectivity()` of `XrayDynMag` | `homogeneous_reflectivity_transmissivity()` |
| `inhomogeneous_reflectivity()` of `XrayDynMag` | `inhomogeneous_reflectivity_transmissivity()` |
| `calc_kerr_effect_from_matrix()` | `homogeneous_rotation_ellipticity()`, `calc_rotation_ellipticity()` |
| `sim.conv_with_function(...)` | `sim.instrument`, or `helpers.conv_with_function()` |

`XrayKin` and `XrayDyn` keep their names and their `homogeneous_reflectivity()` and `inhomogeneous_reflectivity()`, see the examples of the {doc}`kinematical <examples/xray_diffraction/kinematical_xray>` and the {doc}`dynamical <examples/xray_diffraction/dynamical_xray>` X-ray diffraction.
The {doc}`scattering overview <examples/scattering/scattering_overview>` compares all formalisms, their polarizations, and their methods.

```python
# 2.4
dyn_mag = ud.XrayDynMag(S, True)
dyn_mag.set_polarization(3, 0)
R, R_phi, T, T_phi = dyn_mag.homogeneous_reflectivity()

# 3.0
sim = ud.Elzo(S, True)
sim.set_polarization("sigma", "none")
res = sim.homogeneous_reflectivity_transmissivity()
res.R, res.R_phi, res.T, res.T_phi
```

### Multilayer formalisms

- All multilayer formalisms take the dielectric tensor of the layers, which must be set, e.g. by `Dielectric.from_atoms()`.
- A `UnitCell` is treated by `Elzo` as any other layer by its dielectric tensor and does not show Bragg peaks anymore, for which `XrayDyn` is used.
- Unpolarized light is the incoherent average of $\sigma$ and $\pi$ instead of a linear polarization at 45°.
- The homogeneous methods take the explicit arguments `strains`, `magnetizations`, and `temps`, and all further arguments are keyword-only.
- The rotation and ellipticity of the Kerr and Faraday effect are shown in the examples of the {doc}`transient Kerr effect <examples/optics/transient_kerr_effect>`, the {doc}`XUV polarimetry <examples/xray_scattering/XUV_polarimetry>`, the {doc}`XMCD of GdFeCo <examples/xray_scattering/XMCD_GdFeCo>`, and the {doc}`Voigt effect of Co <examples/xray_scattering/Voigt_Co>`.

### Instrument function instead of convolutions

The angular, spectral, and temporal resolution, the footprint, offsets, and background are given by the `InstrumentParameters` in `sim.instrument` and are applied by every calculation, also by the `calc_*()` methods for fits:

```python
# 2.4
R_conv = dyn.conv_with_function(R_hom[0, :], dyn._qz[0, :], handle)

# 3.0
dyn.instrument.theta_resolution = "gauss"
dyn.instrument.theta_width = 0.05 * u.deg
res = dyn.homogeneous_reflectivity()
```

See the {doc}`example of the instrument function <examples/scattering/instrument_function>`, and the {doc}`data fitting example <examples/xray_scattering/data_fitting>` for the `calc_*()` methods with an instrument in a fit.

### Experiment and coordinates

- The photon energy and the incidence angle or scattering vector are kept in `sim.experiment`; `sim.energy`, `sim.theta`, and `sim.qz` remain as shortcuts, while the private `sim._qz` and `update_experiment()` are removed.
- The scanned one of `theta` and `qz` is a 1D coordinate of a result, e.g. `res.theta` instead of `res.theta[0, :]` for a scan of the incidence angle.
- Unknown or unsupported polarizations raise a `ValueError` instead of a fallback, and `pol_in_state` and `pol_out_state` are set only by `set_polarization()`.
- `calc_type="distributed"` is removed, as `calc_type="parallel"` runs on a cluster by its Dask client.

## Changed results

Besides the changes of the syntax, the following bug fixes change the results of 2.4, each with the pull request that fixed it:

- the heat diffusion:
  - half the control volume of the boundary nodes and the boundary value of a `temperature` boundary condition [#276](https://github.com/dschick/udkm1Dsim/pull/276)
  - the multilayer absorption profile of $s$-polarized light [#252](https://github.com/dschick/udkm1Dsim/pull/252) and of a backside excitation at oblique incidence [#256](https://github.com/dschick/udkm1Dsim/pull/256)
- the phonons:
  - the free backside of `PhononAna` [#231](https://github.com/dschick/udkm1Dsim/pull/231), see [#186](https://github.com/dschick/udkm1Dsim/issues/186)
  - the `phonon_damping` of `PhononNum` as dashpot between neighbouring layers [#247](https://github.com/dschick/udkm1Dsim/pull/247)
  - the force of the thermal expansion of the numba backend of `PhononNum` [#280](https://github.com/dschick/udkm1Dsim/pull/280)
- the `LLB`:
  - the sign of the exchange field between layers, the thermal field above the Curie temperature, the parameter $q_s$ of the quantum `LLB`, the anisotropy field, and the linear interpolation of the temperature and external field in time [#233](https://github.com/dschick/udkm1Dsim/pull/233)
  - the signed exchange between sublattices [#276](https://github.com/dschick/udkm1Dsim/pull/276)
  - the quantum `LLB` at very low temperatures [#275](https://github.com/dschick/udkm1Dsim/pull/275)
- the magnetization: a `gyromagnetic_ratio` given as frequency [#273](https://github.com/dschick/udkm1Dsim/pull/273)
- the scattering:
  - the $q_z$-dependence of the Cromer-Mann form factors and their coefficients [#228](https://github.com/dschick/udkm1Dsim/pull/228), see [#226](https://github.com/dschick/udkm1Dsim/issues/226), and the Cromer-Mann form factors of ions [#272](https://github.com/dschick/udkm1Dsim/pull/272)
  - the transmission of `XrayDyn` without Debye-Waller factor [#247](https://github.com/dschick/udkm1Dsim/pull/247)
  - a homogeneous strain of `XrayKin` [#280](https://github.com/dschick/udkm1Dsim/pull/280)
  - the unpolarized light and the analytical eigenmodes of `Elzo` [#247](https://github.com/dschick/udkm1Dsim/pull/247)
  - the elliptical analyzers [#272](https://github.com/dschick/udkm1Dsim/pull/272)
  - the transmission of rough interfaces of `Parratt` [#274](https://github.com/dschick/udkm1Dsim/pull/274)
- the form factors: the susceptibility from the atomic form factors by the CODATA constants, which changes by 7e-4 relative [#276](https://github.com/dschick/udkm1Dsim/pull/276)

See the "Fixed" sections of the {doc}`changelog` for the size of each change.
