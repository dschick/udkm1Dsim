#!/usr/bin/env python

import copy
import warnings
from pathlib import Path

import numpy as np
import pytest
from pint.testing import assert_allclose, assert_equal

from udkm1Dsim import (
    Atom,
    AtomMixed,
    AtomMixedParameters,
    AtomParameters,
    Layer,
    VectorParameter,
    u,
)

# tests


@pytest.mark.parametrize(
    "fixture_name, expected",
    [("atom_iron", "Fe"), ("atom_dysprosium", "Dy"), ("atom_mixed", "DyFe")],
)
def test_atom_symbol(request, fixture_name, expected):
    atom = request.getfixturevalue(fixture_name)
    assert atom.symbol == expected


@pytest.mark.parametrize(
    "fixture_name, expected",
    [("atom_iron", "Fe"), ("atom_dysprosium", "Dy"), ("atom_mixed", "DyFe")],
)
def test_atom_id(request, fixture_name, expected):
    atom = request.getfixturevalue(fixture_name)
    assert atom.id == expected


@pytest.mark.parametrize(
    "fixture_name, expected",
    [("atom_iron", "Iron"), ("atom_dysprosium", "Dysprosium"), ("atom_mixed", "DyFe")],
)
def test_atom_name(request, fixture_name, expected):
    atom = request.getfixturevalue(fixture_name)
    assert atom.name == expected


@pytest.mark.parametrize(
    "fixture_name, expected", [("atom_iron", 0), ("atom_dysprosium", 1), ("atom_mixed", 0.4)]
)
def test_atom_ionicity(request, fixture_name, expected):
    atom = request.getfixturevalue(fixture_name)
    assert atom.ionicity == expected


@pytest.mark.parametrize(
    "fixture_name, expected", [("atom_iron", 26), ("atom_dysprosium", 66), ("atom_mixed", 42)]
)
def test_atom_atomic_number_z(request, fixture_name, expected):
    atom = request.getfixturevalue(fixture_name)
    assert atom.atomic_number_z == expected


@pytest.mark.parametrize(
    "fixture_name, expected",
    [("atom_iron", 55.845), ("atom_dysprosium", 162.5), ("atom_mixed", 98.507)],
)
def test_atom_mass_number_a(request, fixture_name, expected):
    atom = request.getfixturevalue(fixture_name)
    assert atom.mass_number_a == expected


@pytest.mark.parametrize(
    "fixture_name, expected",
    [
        ("atom_iron", 9.273e-26 * u.kg),
        ("atom_dysprosium", 2.698e-25 * u.kg),
        ("atom_mixed", 1.636e-25 * u.kg),
    ],
)
def test_atom_mass(request, fixture_name, expected):
    atom = request.getfixturevalue(fixture_name)
    assert_allclose(atom.mass, expected, rtol=1e-3)


@pytest.mark.parametrize(
    "fixture_name, expected",
    [("atom_iron", [20.83314, 4.7737, 3.0272]), ("atom_dysprosium", [14.92335, 10.9656, 0.46755])],
)
def test_atom_atomic_form_factor_coeff(request, fixture_name, expected):
    atom = request.getfixturevalue(fixture_name)
    assert np.allclose(atom.atomic_form_factor_coeff[10], np.array(expected))


@pytest.mark.parametrize(
    "fixture_name, expected",
    [
        (
            "atom_iron",
            [26.0, 0.0, 11.7695, 7.3573, 3.5222, 2.3045, 4.7611, 0.3072, 15.3535, 76.8805, 1.0369],
        ),
        (
            "atom_dysprosium",
            [
                66.0,
                0.0,
                26.507,
                17.6383,
                14.5596,
                2.96577,
                2.1802,
                0.202172,
                12.1899,
                111.874,
                4.29728,
            ],
        ),
    ],
)
def test_atom_cromer_mann_coeff(request, fixture_name, expected):
    atom = request.getfixturevalue(fixture_name)
    assert np.allclose(atom.cromer_mann_coeff, np.array(expected))


@pytest.mark.parametrize(
    "fixture_name, expected",
    [("atom_iron", [5.0148e02, 1.6077e-02, 0.0000e00]), ("atom_dysprosium", [5000.0, 0.0, 0.0])],
)
def test_atom_magnetic_form_factor_coeff(request, fixture_name, expected):
    atom = request.getfixturevalue(fixture_name)
    assert np.allclose(atom.magnetic_form_factor_coeff[4], np.array(expected))


# atom_mixed must read atomic form factors from an external file and is hence excluded here
@pytest.mark.parametrize("fixture_name", ["atom_iron", "atom_dysprosium"])
def test_atom_read_atomic_form_factor_coeff(request, fixture_name):
    atom = request.getfixturevalue(fixture_name)
    atom.read_atomic_form_factor_coeff(source="chantler")
    atom.read_atomic_form_factor_coeff(source="henke")
    with pytest.raises(ValueError):
        atom.read_atomic_form_factor_coeff(source="wrong")


@pytest.mark.parametrize(
    "fixture_name, expected",
    [
        ("atom_iron", np.complex128(3.84 - 1.85j)),
        ("atom_dysprosium", np.complex128(36.00 - 11.25j)),
        ("atom_mixed", np.complex128(16.71 - 5.61j)),
    ],
)
def test_atom_get_atomic_form_factor(request, fixture_name, expected):
    atom = request.getfixturevalue(fixture_name)
    assert atom.get_atomic_form_factor(700) == pytest.approx(expected, abs=1e-2)


@pytest.mark.parametrize("fixture_name", ["atom_iron", "atom_dysprosium", "atom_mixed"])
@pytest.mark.parametrize("energy", [700, 8000])
def test_atom_get_cm_atomic_form_factor_at_zero_qz(request, fixture_name, energy):
    # for q_z -> 0, the Cromer-Mann form factor is the energy-dependent one of
    # the neutral atom less the tabulated ionicity, e.g. of Dy1+ the neutral
    # one, which is the closest tabulated ionicity
    atom = request.getfixturevalue(fixture_name)
    constituents = getattr(atom, "atoms", None) or [(atom, 1)]
    ionicity = sum(a.cromer_mann_coeff[1] * fraction for a, fraction in constituents)
    assert atom.get_cm_atomic_form_factor(energy, 0)[0, 0] == pytest.approx(
        atom.get_atomic_form_factor(energy) - ionicity, abs=0.1
    )


@pytest.mark.parametrize("symbol, ionicity", [("Fe", 3), ("O", -2), ("Sr", 2), ("Ti", 4)])
def test_atom_get_cm_atomic_form_factor_of_ions(symbol, ionicity):
    """the tabulated f_1 and f_2 are the ones of the neutral atom, so that an
    ion has I electrons less at q_z = 0 and scatters as the neutral atom at
    large q_z, where the core electrons dominate"""
    neutral, ion = Atom(symbol), Atom(symbol, ionicity=ionicity)
    qz = np.array([[0, 8e10]])  # (1/m), i.e. sin(theta)/lambda of 0.64 (1/Å)
    f_neutral = neutral.get_cm_atomic_form_factor(8000, qz)[0]
    f_ion = ion.get_cm_atomic_form_factor(8000, qz)[0]
    assert f_ion[0] == pytest.approx(f_neutral[0] - ionicity, abs=0.1)
    assert f_ion[1] == pytest.approx(f_neutral[1], abs=0.1)
    assert np.all(f_ion.imag == f_neutral.imag)


# f_0(sin(theta)/lambda) of Hubbell et al., J. Phys. Chem. Ref. Data 4, 471 (1975),
# as given by xraylib 4.3.0, FF_Rayl(Z, sin(theta)/lambda)
F0_HUBBELL = {
    "O": {0.25: 4.805, 0.5: 2.335, 1.0: 1.376},
    "Fe": {0.25: 18.340, 0.5: 11.468, 1.0: 6.515},
    "Sr": {0.25: 27.794, 0.5: 19.839, 1.0: 10.699},
}


@pytest.mark.parametrize("symbol", F0_HUBBELL)
def test_atom_get_cm_atomic_form_factor_qz_dependence(symbol):
    atom = Atom(symbol)
    p = atom.atomic
    f_cm_0 = np.sum(p.cromer_mann_a.magnitude) + p.cromer_mann_c.magnitude
    f_0 = atom.get_cm_atomic_form_factor(8000, 0)[0, 0]
    for s, f0_ref in F0_HUBBELL[symbol].items():
        qz = 4 * np.pi * s / u.angstrom
        f_cm = atom.get_cm_atomic_form_factor(8000 * u.eV, qz)[0, 0] - f_0 + f_cm_0
        # the analytical approximation agrees within its accuracy of about 1 %
        assert f_cm.real == pytest.approx(f0_ref, rel=1e-2)


@pytest.mark.parametrize("fixture_name", ["atom_iron", "atom_dysprosium", "atom_mixed"])
def test_atom_read_magnetic_form_factor_coeff(request, fixture_name):
    atom = request.getfixturevalue(fixture_name)
    atom.read_magnetic_form_factor_coeff()


@pytest.mark.parametrize(
    "fixture_name, expected",
    [
        ("atom_iron", np.complex128(1.11 - 0.01j)),
        ("atom_dysprosium", np.complex128(0j)),
        ("atom_mixed", np.complex128(0.67 - 0.01j)),
    ],
)
def test_atom_get_magnetic_form_factor(request, fixture_name, expected):
    atom = request.getfixturevalue(fixture_name)
    assert atom.get_magnetic_form_factor(700) == pytest.approx(expected, abs=1e-2)


@pytest.mark.parametrize(
    "fixture_name, expected",
    [
        ("atom_iron", [0.5, 0 * u.deg, 180 * u.deg]),
        ("atom_dysprosium", [0, 0 * u.deg, 0 * u.deg]),
        ("atom_mixed", [0, 0 * u.deg, 0 * u.deg]),
    ],
)
def test_atom_magnetization(request, fixture_name, expected):
    atom = request.getfixturevalue(fixture_name)
    r, phi, gamma = atom.atomic.magnetization.polar
    assert r.magnitude == expected[0]
    assert_equal(phi, expected[1])
    assert_equal(gamma, expected[2])


@pytest.mark.parametrize(
    "fixture_name, cls_name",
    [("atom_iron", "Atom"), ("atom_dysprosium", "Atom"), ("atom_mixed", "AtomMixed")],
)
def test_atom_repr(request, fixture_name, cls_name):
    atom = request.getfixturevalue(fixture_name)
    text = repr(atom)
    assert text.startswith(f"{cls_name}: {atom.name}\nID: {atom.id}\nSymbol: {atom.symbol}\n")
    assert "Atom Parameters" not in text  # the table of the group without its title
    assert "mass_number" in text and "Symbol" in text
    assert str(atom) == repr(atom)
    html = atom._repr_html_()
    assert html.startswith(f"<h3>{cls_name}: {atom.name}</h3>")
    assert "<td>mass_number</td>" in html


@pytest.mark.parametrize("fixture_name", ["atom_iron", "atom_dysprosium", "atom_mixed"])
def test_atom_read_atomic_form_factor_coeff_from_file(request, fixture_name):
    # a copy keeps the tables of the module-scoped atoms for later tests
    atom = copy.deepcopy(request.getfixturevalue(fixture_name))
    filename = Path.joinpath(Path(__file__).parent, "data", "Fe.cf")
    atom.read_atomic_form_factor_coeff(filename=filename)
    with pytest.raises(FileNotFoundError):
        atom.read_atomic_form_factor_coeff(filename="wrong")


@pytest.mark.parametrize("fixture_name", ["atom_iron", "atom_dysprosium", "atom_mixed"])
def test_atom_read_magnetic_form_factor_coeff_from_file(request, fixture_name):
    # a copy keeps the tables of the module-scoped atoms for later tests
    atom = copy.deepcopy(request.getfixturevalue(fixture_name))
    # magnetic and electronic form factor files have the same format
    filename = Path.joinpath(Path(__file__).parent, "data", "Fe.cf")
    mag_coeff = atom.read_magnetic_form_factor_coeff(filename=filename)
    atom.magnetic_form_factor_coeff = mag_coeff
    atom.get_magnetic_form_factor(700)
    with pytest.raises(FileNotFoundError):
        atom.read_magnetic_form_factor_coeff(filename="wrong")


# ============================================================================
# parameter groups of atoms
# ============================================================================


def test_atom_parameters(atom_iron):
    assert isinstance(atom_iron.atomic, AtomParameters)
    assert atom_iron.atomic.mass_number.magnitude == atom_iron.mass_number_a
    assert atom_iron.atomic.mass.quantity == atom_iron.mass
    assert atom_iron._mass == atom_iron.mass.magnitude
    symbols = {name: p.symbol for name, p in atom_iron.atomic._parameters().items()}
    assert symbols == {
        "atomic_number": "Z",
        "mass_number": "A",
        "mass": "m",
        "ionicity": "I",
        "magnetization": r"\mathbf{m}",
        "cromer_mann_a": "a",
        "cromer_mann_b": "b",
        "cromer_mann_c": "c",
    }


def test_atom_mass_is_derived_from_mass_number(atom_iron):
    assert_allclose(atom_iron.mass, atom_iron.mass_number_a * u.atomic_mass_constant)
    with pytest.raises(AttributeError):
        atom_iron.mass = 1 * u.kg


@pytest.mark.parametrize("cls", ["Atom", "AtomMixed", "Layer"])
def test_magnetization_of_atoms_and_layers_is_identical(cls):
    if cls == "Atom":
        obj = Atom("Fe")
    elif cls == "AtomMixed":
        obj = AtomMixed("FeCr")
    else:
        obj = Layer("Fe", "Fe")
    group = obj.magnetic if cls == "Layer" else obj.atomic
    assert isinstance(group.magnetization, VectorParameter)
    assert group.magnetization.symbol == r"\mathbf{m}"
    group.magnetization.polar = (1, 90 * u.deg, 270 * u.deg)
    # the gamma angle is given in -180 .. 180 deg
    assert_allclose(group.magnetization.polar[2], -90 * u.deg)
    assert np.allclose(obj.magnetization.magnitude, [0, -1, 0])
    # a negative amplitude reverses the direction and keeps the angles
    group.magnetization.polar = (-1, 0 * u.deg, 0 * u.deg)
    assert np.allclose(obj.magnetization.magnitude, [0, 0, -1])
    assert_allclose(group.magnetization.polar[1], 0 * u.deg)
    # the tables show the cartesian components
    group.magnetization.set((0, 1, 2))
    rows = group.magnetization._table_rows("text")
    assert [row[0] for row in rows] == ["x", "y", "z"]
    assert [row[1] for row in rows] == ["0", "1", "2"]
    assert [row[2] for row in rows] == ["", "", ""]


def test_atom_negative_mag_amplitude():
    atom = Atom("Fe", magnetization={"r": -0.5, "phi": 90 * u.deg, "gamma": 0 * u.deg})
    assert_allclose(atom.atomic.magnetization.r, -0.5 * u.dimensionless)
    assert_allclose(atom.atomic.magnetization.phi, 90 * u.deg)
    np.testing.assert_array_equal(atom.magnetization.magnitude, [-0.5, 0, 0])
    atom.magnetization = {"r": 2}
    np.testing.assert_array_equal(atom.magnetization.magnitude, [2, 0, 0])


MAGNETIZATION_INPUTS = [
    (0.0, 1.0, 0.0),
    np.array([0.0, 1.0, 0.0]),
    [0.0, 1.0, 0.0] * u.dimensionless,
    {"r": 1, "phi": 90 * u.deg, "gamma": 90 * u.deg},
    {"r": 1, "phi": 90 * u.deg, "gamma": 0.25 * u.turn},  # any angular unit
    {"r": 1, "phi": np.pi / 2 * u.rad, "gamma": np.pi / 2 * u.rad},
    {"x": 0, "y": 1, "z": 0},
    {"y": 1},  # the missing components are zero
    VectorParameter.from_polar("", 1, 90 * u.deg, 90 * u.deg),
]


def _magnetized(cls, magnetization, how):
    """Atom, AtomMixed, or Layer with the given magnetization, which is set on
    initialization, by its parameter group, or by assignment afterwards."""
    if how == "assignment":
        obj = _magnetized(cls, (0, 0, 0), "init")
        obj.magnetization = magnetization
        return obj
    if cls == "Layer":
        if how == "group":
            return Layer("Fe", "Fe", magnetic={"magnetization": magnetization})
        return Layer("Fe", "Fe", magnetization=magnetization)
    if cls == "Atom":
        return Atom("Fe", magnetization=magnetization)
    return AtomMixed("FeCr", magnetization=magnetization)


@pytest.mark.parametrize("magnetization", MAGNETIZATION_INPUTS)
@pytest.mark.parametrize(
    "cls, how",
    [
        # only layers are given parameter groups
        (cls, how)
        for cls in ["Atom", "AtomMixed", "Layer"]
        for how in ["init", "group", "assignment"]
        if how != "group" or cls == "Layer"
    ],
)
def test_magnetization_input(cls, how, magnetization):
    obj = _magnetized(cls, magnetization, how)
    np.testing.assert_allclose(obj.magnetization.magnitude, [0, 1, 0], atol=1e-15)
    group = obj.magnetic if cls == "Layer" else obj.atomic
    assert_allclose(group.magnetization.phi, 90 * u.deg)
    assert_allclose(group.magnetization.gamma, 90 * u.deg)


@pytest.mark.parametrize("cls", ["Atom", "AtomMixed", "Layer"])
def test_magnetization_partial_polar_input_keeps_angles(cls):
    obj = _magnetized(cls, {"r": 1, "phi": 90 * u.deg, "gamma": 45 * u.deg}, "init")
    obj.magnetization = {"r": -2}
    group = obj.magnetic if cls == "Layer" else obj.atomic
    assert_allclose(group.magnetization.r, -2 * u.dimensionless)
    assert_allclose(group.magnetization.phi, 90 * u.deg)
    assert_allclose(group.magnetization.gamma, 45 * u.deg)
    np.testing.assert_allclose(obj.magnetization.magnitude, [-np.sqrt(2), -np.sqrt(2), 0])


@pytest.mark.parametrize("cls", [Atom, AtomMixed])
@pytest.mark.parametrize("key", ["mag_amplitude", "mag_phi", "mag_gamma"])
def test_atom_removed_magnetization_shortcuts(cls, key):
    symbol = "Fe" if cls is Atom else "FeCr"
    with pytest.raises(TypeError, match=f"'{key}' were removed in version 3.0.0"):
        cls(symbol, **{key: 1})
    # as attributes, which were assigned silently without effect before (#266)
    atom = cls(symbol, magnetization={"r": 1, "phi": 90 * u.deg, "gamma": 270 * u.deg})
    before = atom.magnetization.magnitude.copy()
    message = f"'{cls.__name__}.{key}' was removed in version 3.0, use atom.magnetization"
    with pytest.raises(AttributeError, match=message):
        setattr(atom, key, 0.5)
    with pytest.raises(AttributeError, match=message):
        getattr(atom, key)
    np.testing.assert_array_equal(atom.magnetization.magnitude, before)


@pytest.mark.parametrize(
    "cls, kwargs, message",
    [
        (
            Atom,
            {"magnetisation": (0, 0, 1)},
            r"'magnetisation' \(did you mean 'magnetization'\?\)",
        ),
        (Atom, {"name": "iron"}, r"Atom\(\) got an unexpected keyword argument 'name'"),
        (AtomMixed, {"ionicity": 1}, r"AtomMixed\(\) got an unexpected keyword argument"),
    ],
)
def test_atom_rejects_unknown_keyword_arguments(cls, kwargs, message):
    """misspelled keyword arguments would be ignored silently otherwise"""
    with pytest.raises(TypeError, match=message):
        cls("Fe", **kwargs)


@pytest.mark.parametrize(
    "magnetization", [{"r": 1, "x": 0}, {"amplitude": 1}, {}, {"R": 1, "phi": 0}]
)
def test_magnetization_invalid_dict(magnetization):
    with pytest.raises(ValueError, match="polar components"):
        Atom("Fe", magnetization=magnetization)
    with pytest.raises(ValueError, match="polar components"):
        Layer("Fe", "Fe", magnetization=magnetization)


def test_magnetization_bare_angles():
    # bare numbers are ambiguous angles
    with pytest.raises(TypeError, match="angle phi"):
        Atom("Fe", magnetization={"r": 1, "phi": 90, "gamma": 0 * u.deg})
    with pytest.raises(TypeError, match="angle gamma"):
        Layer("Fe", "Fe", magnetization={"r": 1, "phi": 90 * u.deg, "gamma": 0})


def test_atom_mixed_parameters(atom_mixed, atom_iron, atom_dysprosium):
    assert isinstance(atom_mixed.atomic, AtomMixedParameters)
    assert_allclose(atom_mixed.mass, 0.6 * atom_iron.mass + 0.4 * atom_dysprosium.mass)
    # the mass of a mixed atom is also available as float in kg
    assert atom_mixed._mass == atom_mixed.mass.magnitude


@pytest.mark.parametrize("attribute", ["atomic_number_z", "mass_number_a", "ionicity", "mass"])
def test_atom_mixed_derived_parameters_are_read_only(atom_mixed, attribute):
    with pytest.raises(AttributeError):
        setattr(atom_mixed, attribute, 1)


def test_atom_parameters_are_copied(atom_iron):
    atom = copy.deepcopy(atom_iron)
    atom.magnetization = {"r": 0.1}
    assert atom_iron.atomic.magnetization.r != 0.1
    assert atom.atomic is not atom_iron.atomic


def test_atom_cromer_mann_parameters(atom_iron):
    p = atom_iron.atomic
    cm = atom_iron.cromer_mann_coeff
    # the coefficients as read from the parameter file, including Z and ionicity
    assert np.array_equal(cm[0:2], [26, 0])
    assert np.array_equal(p.cromer_mann_a.magnitude, cm[2:6])
    assert np.array_equal(p.cromer_mann_b.magnitude, cm[6:10])
    assert p.cromer_mann_c.magnitude == cm[10]
    assert p.cromer_mann_b.unit == u.angstrom**2


def test_atom_mixed_has_no_cromer_mann_parameters(atom_mixed):
    assert not hasattr(atom_mixed.atomic, "cromer_mann_a")
    assert "cromer_mann" not in repr(atom_mixed)


@pytest.mark.parametrize("fixture_name", ["atom_iron", "atom_mixed"])
def test_atom_get_cm_atomic_form_factor_units(request, fixture_name):
    # Quantities in any unit and floats in eV and 1/m give the same result
    atom = request.getfixturevalue(fixture_name)
    expected = atom.get_cm_atomic_form_factor(8000, 3e10)
    for energy, qz in [
        (8000 * u.eV, 3 / u.angstrom),
        (8 * u.keV, 30 / u.nm),
        (8000, 3e10 / u.m),
        (8 * u.keV, 3e10),
    ]:
        assert atom.get_cm_atomic_form_factor(energy, qz) == pytest.approx(expected)
    # a float of 1 is taken in 1/m and hence equal to q_z = 0, not to 1/Å
    assert atom.get_cm_atomic_form_factor(8000, 1) == pytest.approx(
        atom.get_cm_atomic_form_factor(8000, 0)
    )


@pytest.mark.parametrize("fixture_name", ["atom_iron", "atom_mixed"])
@pytest.mark.parametrize("method", ["get_atomic_form_factor", "get_magnetic_form_factor"])
def test_atom_get_form_factor_units(request, fixture_name, method):
    # Quantities in any unit and floats in eV give the same result
    get = getattr(request.getfixturevalue(fixture_name), method)
    expected = get(700)
    assert get(700 * u.eV) == pytest.approx(expected)
    assert get(0.7 * u.keV) == pytest.approx(expected)


@pytest.mark.parametrize("attribute", ["atomic_number_z", "mass_number_a"])
def test_atom_atomic_and_mass_number_are_read_only(atom_iron, attribute):
    with pytest.raises(AttributeError, match="given by its symbol"):
        setattr(atom_iron, attribute, 5)


def test_atom_ionicity_updates_cromer_mann_coeff():
    atom = Atom("Dy")
    assert atom.cromer_mann_coeff[1] == 0
    atom.ionicity = 3
    assert atom.cromer_mann_coeff[1] == 3
    assert np.array_equal(atom.cromer_mann_coeff, Atom("Dy", ionicity=3).cromer_mann_coeff)
    # also changes via the parameter group are taken into account
    atom.atomic.ionicity.magnitude = 0
    assert np.array_equal(atom.cromer_mann_coeff, Atom("Dy").cromer_mann_coeff)


@pytest.mark.parametrize(
    "symbol, ionicity, closest",
    [
        ("Dy", 1, 0),
        ("Dy", 2, 3),
        ("Fe", 1, 0),  # equally close to 0 and 2, the one closer to the neutral atom
        ("O", -3, -2),
        ("Si", 50, 4),  # not the valence entry of ionicity 99
    ],
)
def test_atom_cromer_mann_coeff_of_closest_ionicity(symbol, ionicity, closest):
    with pytest.warns(UserWarning, match=f"closest ionicity {closest}"):
        atom = Atom(symbol, ionicity=ionicity)
    assert atom.ionicity == ionicity
    assert atom.cromer_mann_coeff[1] == closest
    # the coefficients are only read again on a change of the ionicity
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        atom.atomic.magnetization.r = 0.5


# ============================================================================
# form factors: spectral inputs, ranges, sources, and errors
# ============================================================================


def test_atom_form_factor_spectral_input():
    atom = Atom("Fe")
    # the wavelength of 700 eV
    np.testing.assert_allclose(
        atom.get_atomic_form_factor((700 * u.eV).to("nm", "sp")), atom.get_atomic_form_factor(700)
    )
    assert np.shape(atom.get_atomic_form_factor([700, 710])) == (2,)
    assert np.ndim(atom.get_atomic_form_factor(700)) == 0


def test_atom_form_factor_out_of_range():
    atom = Atom("Fe")
    lo, hi = atom.atomic_form_factor_range
    assert lo == pytest.approx(10.69, abs=0.01)
    with pytest.raises(
        ValueError, match=r"Fe \(Chantler\)\nis not defined for the photon energy 5 eV"
    ):
        atom.get_atomic_form_factor(5)
    with pytest.raises(ValueError, match="for the wavelength 200 nm,\nbut only from 0.04131 nm"):
        atom.get_atomic_form_factor(200 * u.nm)
    # invalid entries of Henke et al. are not interpolated
    henke = Atom("Fe", atomic_form_factor_source="henke")
    assert henke.form_factor_source() == "Henke"
    assert henke.atomic_form_factor_range[0] > 10
    with pytest.raises(ValueError, match=r"\(Henke\)"):
        henke.get_atomic_form_factor(20)


def test_atom_form_factor_sources_and_display():
    atom = Atom("Fe")
    assert atom.form_factor_source() == "Chantler"
    assert atom.form_factor_source("gyrotropic") == "Fe.mf"
    assert atom.has_magnetic_form_factor
    text = repr(atom)
    assert "Atomic form factors: Chantler from 10.69 eV to 30.01 keV" in text
    assert "Magnetic form factors: Fe.mf from" in text
    assert "Atomic form factors: Chantler" in atom._repr_html_()
    # custom tables
    atom.atomic_form_factor_coeff = np.array([[700, 1, 2], [710, 3, 4]])
    assert atom.form_factor_source() == "custom"
    assert atom.get_atomic_form_factor(705) == pytest.approx(2 - 3j)
    # without magnetic form factors
    atom.magnetic_form_factor_coeff = None
    assert atom.form_factor_source("gyrotropic") is None
    assert not atom.has_magnetic_form_factor
    assert atom.get_magnetic_form_factor(1e6) == 0
    assert atom.magnetic_form_factor_range == (-np.inf, np.inf)
    assert "Magnetic form factors: not tabulated" in repr(atom)


def test_atom_mld_form_factors(mld_form_factor_file):
    """MLD form factors m2 = f_par - f_perp of an .mf2 file, see #155"""
    plain = Atom("Co")
    assert plain.form_factor_source("mld") is None
    assert not plain.has_mld_form_factor
    assert plain.get_mld_form_factor(750) == 0
    assert plain.mld_form_factor_range == (-np.inf, np.inf)
    assert "MLD" not in repr(plain)
    # the hash of atoms without MLD form factors is unchanged
    assert len(plain._hash_params()) == 6
    atom = Atom("Co", mld_form_factor_path=mld_form_factor_file)
    assert atom.form_factor_source("mld") == "test.mf2"
    assert atom.has_mld_form_factor
    assert atom.mld_form_factor_range == (700, 800)
    assert atom.get_mld_form_factor(725) == pytest.approx(1 - 0.5j)
    assert "MLD form factors: test.mf2 from 700 eV to 800 eV" in repr(atom)
    assert atom.hash != plain.hash
    with pytest.raises(ValueError, match="The MLD form factor of Co"):
        atom.get_mld_form_factor(900)
    # the susceptibility converts like the atomic form factor f = f1 - i f2
    energy = np.array([725.0, 750.0])
    chi0, _ = atom.get_susceptibility(energy, 8900)
    np.testing.assert_allclose(
        atom.get_mld_susceptibility(energy, 8900) / atom.get_mld_form_factor(energy),
        chi0 / atom.get_atomic_form_factor(energy),
    )
    with pytest.raises(ValueError, match="part must be one of"):
        atom.form_factor_source("magnetic")
    # averaged by the fractions of a mixed atom without own table
    mixed = AtomMixed("CoFe")
    mixed.add_atom(atom, 0.5)
    mixed.add_atom(Atom("Fe"), 0.5)
    assert mixed.has_mld_form_factor
    assert mixed.form_factor_source("mld") == "averaged from the constituents"
    assert mixed.get_mld_form_factor(725) == pytest.approx(0.5 - 0.25j)
    own = AtomMixed("CoFe", mld_form_factor_path=mld_form_factor_file)
    assert own.form_factor_source("mld") == "test.mf2"


def test_atom_mixed_form_factor_ranges():
    iron = Atom("Fe")
    rhodium = Atom("Rh")
    mixed = AtomMixed("FeRh")
    mixed.add_atom(iron, 0.5)
    mixed.add_atom(rhodium, 0.5)
    assert mixed.form_factor_source() == "averaged from the constituents"
    assert mixed.atomic_form_factor_range == (
        max(iron.atomic_form_factor_range[0], rhodium.atomic_form_factor_range[0]),
        min(iron.atomic_form_factor_range[1], rhodium.atomic_form_factor_range[1]),
    )
    assert mixed.has_magnetic_form_factor
    # the error is raised by the constituent in the unit of the input
    with pytest.raises(ValueError, match="for the wavelength 200 nm"):
        mixed.get_atomic_form_factor(200 * u.nm)


def test_atom_form_factor_table_follows_the_coefficients():
    atom = Atom("Fe")
    energy = np.array([700.0])
    reference = atom.get_atomic_form_factor(energy)
    assert atom._cached_form_factor_table("nonmagnetic") is atom._cached_form_factor_table(
        "nonmagnetic"
    )
    atom.atomic_form_factor_coeff[:, 1] *= 2  # changed in place
    assert not np.allclose(atom.get_atomic_form_factor(energy), reference)


@pytest.mark.parametrize(
    "change",
    [
        lambda atom: setattr(atom, "id", "other"),
        lambda atom: setattr(atom, "ionicity", 2),
        lambda atom: setattr(atom, "magnetization", (0, 0, 1)),
        lambda atom: setattr(atom.atomic.magnetization, "phi", 90 * u.deg),
        lambda atom: setattr(atom, "cromer_mann_coeff", atom.cromer_mann_coeff * 1.01),
        lambda atom: setattr(atom, "atomic_form_factor_coeff", atom.atomic_form_factor_coeff * 2),
        lambda atom: setattr(atom, "magnetic_form_factor_coeff", None),
    ],
)
def test_atom_hash_follows_its_inputs(atom_iron, change):
    atom = copy.deepcopy(atom_iron)  # do not alter the module-scoped fixture
    old_hash = atom.hash
    assert atom.hash == old_hash == copy.deepcopy(atom_iron).hash
    change(atom)
    assert atom.hash != old_hash


def test_atom_mixed_hash_follows_its_constituents(atom_mixed):
    mixed = copy.deepcopy(atom_mixed)  # do not alter the module-scoped fixture
    hashes = {mixed.hash}
    mixed.atoms[0][0].magnetization = (1, 0, 0)
    hashes.add(mixed.hash)
    mixed.magnetization = (0, 1, 0)
    hashes.add(mixed.hash)
    mixed.add_atom(Atom("O"), 0.0)
    hashes.add(mixed.hash)
    assert len(hashes) == 4
