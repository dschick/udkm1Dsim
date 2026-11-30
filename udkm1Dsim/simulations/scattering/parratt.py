#!/usr/bin/env python

# The MIT License (MIT)
# Copyright (c) 2020 Daniel Schick
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
# DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE
# OR OTHER DEALINGS IN THE SOFTWARE.

"""Scalar multilayer formalism of :cite:t:`parratt1954` for isotropic layers,
as in `Dyna <https://gitlab.com/dynadevgroup/Dyna>`_."""

__all__ = ["Parratt"]

__docformat__ = "restructuredtext"

import numpy as np

from .berreman import _forward_sqrt
from .multilayer import MultilayerScattering, _layer_runs


class Parratt(MultilayerScattering):
    r"""Parratt

    Multilayer scattering simulations of isotropic layers by the recursion of
    :cite:t:`parratt1954` for the uncoupled :math:`\sigma` (:math:`s`) and
    :math:`\pi` (:math:`p`) polarizations from the X-ray to the optical range.
    It is the fastest formalism, but neglects the magnetization, i.e. the
    gyrotropic part and the magnetic linear dichroism, and requires
    isotropic dielectric tensors of all layers. The interface roughness
    :math:`\sigma_j` is included by the factor of :cite:t:`nevot1980`

    .. math::

        r_j \rightarrow r_j \exp(-2 k_{z,j-1} k_{z,j} \sigma_j^2), \quad
        \tau_j \rightarrow \tau_j \frac{n_j^2 - r_j^2 p_j^2}{n_j (1 - r_j^2)}

    with the normal wave-vector components
    :math:`k_{z,j} = k \sqrt{\varepsilon_j - \cos^2\theta}` above and below the
    interface, the reflection and transmission coefficients :math:`r_j` and
    :math:`\tau_j` of the interface without roughness,
    :math:`n_j = \exp(-(k_{z,j} - k_{z,j-1})^2 \sigma_j^2 / 2)`, and
    :math:`p_j = \exp(-(k_{z,j} + k_{z,j-1})^2 \sigma_j^2 / 2)`. These are the
    coefficients of the roughness matrices of
    :class:`~udkm1Dsim.simulations.scattering.elzo.Elzo` and
    :class:`~udkm1Dsim.simulations.scattering.stepanov.Stepanov`, so that all
    formalisms agree for rough isotropic stacks, also for the transmission,
    fields, and absorption.

    The reflection coefficients of the interfaces are

    .. math::

        r_{s,j} = \frac{k_{z,j-1} - k_{z,j}}{k_{z,j-1} + k_{z,j}}, \quad
        r_{p,j} = \frac{\varepsilon_j k_{z,j-1} - \varepsilon_{j-1} k_{z,j}}
        {\varepsilon_j k_{z,j-1} + \varepsilon_{j-1} k_{z,j}}

    and the transmission is given for the amplitude of the electric field at
    the bottom of the last layer of the substrate, as for the other
    multilayer formalisms. Ported from
    `Dyna <https://gitlab.com/dynadevgroup/Dyna>`_.

    Args:
        S (Structure): sample to do simulations with.
        force_recalc (boolean): force recalculation of results.

    Keyword Args:
        save_data (boolean): true to save simulation results.
        cache_dir (str): path to cached data.
        disp_messages (boolean): true to display messages from within the
            simulations.
        progress_bar (boolean): enable tqdm progress bar.

    """

    _title = "Parratt multilayer scattering simulation"
    # the magnetization is neglected
    _magnetic_fields = False

    @staticmethod
    def _parse_layer_inputs(layer, strain, magnetization):
        """strain as float, while the magnetization is neglected and not
        taken from the layer, which may have several sublattices"""
        strain = float(np.ravel(strain)[0]) if np.size(strain) > 0 else 0.0
        return strain, (0.0, 0.0, 0.0)

    def calc_layer_dielectric_tensor(self, layer, strain=0.0, magnetization=None):
        """calc_layer_dielectric_tensor

        Non-magnetic dielectric tensor of a layer at the photon energies of
        the simulation, which must be isotropic, see
        :meth:`.Layer.get_dielectric_tensor`. The magnetization is neglected.

        Args:
            layer (Layer): homogeneous layer.
            strain (float, optional): strain of the layer. Defaults to 0.
            magnetization (ndarray[float], optional): neglected
                magnetization.

        Returns:
            eps (ndarray[complex]): dielectric tensor of shape (M, 3, 3).

        """
        self._check_isotropic(layer)
        return layer.get_dielectric_tensor(
            self.experiment.energy.magnitude, strain, (0.0, 0.0, 0.0)
        )

    def calc_layer_ref_index(self, layer, strain=0.0):
        """calc_layer_ref_index

        Refractive index of an isotropic layer at the photon energies of the
        simulation from its scalar dielectric function only, see
        :meth:`.Layer.get_ref_index`, which is much faster than the
        dielectric tensor for many layers and strains.

        Args:
            layer (Layer): homogeneous layer.
            strain (float, ndarray[float], optional): strain of the layer, or
                an array of strains of shape (D,), e.g. for D delays.
                Defaults to 0.

        Returns:
            n (ndarray[complex]): refractive index of shape (M,) or (D, M).

        """
        self._check_isotropic(layer)
        return layer.get_ref_index(self.experiment.energy.magnitude, strain)

    def _check_isotropic(self, layer):
        """The formalism requires an isotropic dielectric tensor."""
        dielectric = layer.optical.dielectric
        if dielectric.is_set and not dielectric.is_isotropic:
            raise ValueError(
                f"The formalism of {type(self).__name__} requires an isotropic dielectric tensor, "
                f"but the layer '{layer.id}' is anisotropic! Use BerremanStepanov instead."
            )

    def _layer_constants(self, layer, strain, magnetization, k, k_y2, cache):
        """refractive index, dielectric function, normal wave-vector
        component, phase through the thickness, and roughness of a layer for
        the wavenumbers ``k`` and the squared in-plane wave vector ``k_y2``,
        where an array of strains of shape (D,), e.g. for D delays, gives
        constants of shape (D, M, N). Every constant is calculated only once
        per layer, as the recursion needs it at both interfaces of the
        layer."""
        if np.ndim(strain) > 0 and np.size(strain) > 1:
            strain = np.asarray(strain, dtype=float)
            n = self.calc_layer_ref_index(layer, strain)[..., np.newaxis]
            thickness = layer.structural.thickness.magnitude * (1 + strain)
            thickness = thickness[:, np.newaxis, np.newaxis]
        else:
            strain, _ = self._parse_layer_inputs(layer, strain, magnetization)
            key = (id(layer), strain)
            if cache is not None and key in cache:
                return cache[key]
            n = self.calc_layer_ref_index(layer, strain)[:, np.newaxis]
            thickness = layer.structural.thickness.magnitude * (1 + strain)
        eps = n * n
        k_z = k * _forward_sqrt(eps - k_y2)
        phase = np.exp(1j * k_z * thickness)
        result = (n, eps, k_z, phase, layer.structural.roughness.magnitude)
        if cache is not None and np.ndim(thickness) == 0:
            cache[key] = result
        return result

    def calc_jones_matrices(self, layers, cache=None):
        """calc_jones_matrices

        Calculates the Jones matrices of the reflection and transmission of a
        stack of layers in the linear :math:`(\\sigma, \\pi)` basis, which are
        diagonal and independent of the magnetization.

        Args:
            layers (list[tuple]): layer, strain, and magnetization from the
                superstrate to the substrate, see :meth:`calc_homogeneous_layers`.
            cache (dict, optional): cache of the constants of identical
                layers. Defaults to None.

        Returns:
            (tuple):
            - *R (ndarray[complex])* - Jones matrix of the reflection of shape
              (M, N, 2, 2).
            - *R_phi (ndarray[complex])* - the same Jones matrix for opposite
              magnetization.
            - *T (ndarray[complex])* - Jones matrix of the transmission.
            - *T_phi (ndarray[complex])* - the same Jones matrix for opposite
              magnetization.

        """
        # repetitions of identical layers are handled at once, e.g. of the
        # substrate, as there are no interfaces between them
        runs = _layer_runs(layers)
        # leading dimension of the delays for arrays of strains
        shape = self.experiment.theta.magnitude.shape
        for (_, strain, _), _ in runs:
            if np.size(strain) > 1:
                shape = np.shape(strain) + shape
                break
        X_s = np.zeros(shape, dtype=np.complex128)
        X_p = np.zeros_like(X_s)
        t_s = np.ones_like(X_s)
        t_p = np.ones_like(X_s)
        # recursion from the substrate to the superstrate, where X is the
        # ratio of the up and down amplitudes at the top of the layer below;
        # the constants are calculated on the fly to keep only two layers
        # in memory for arrays of strains
        k = self.experiment.k.magnitude[:, np.newaxis]
        k_y2 = self._in_plane_wavevector() ** 2

        def constants(run):
            # the phase through all repetitions of the layer
            entry, count = run
            n, eps, k_z, phase, sigma = self._layer_constants(*entry, k, k_y2, cache)
            return n, eps, k_z, phase if count == 1 else phase**count, sigma

        below = constants(runs[-1])
        for j in range(len(runs) - 1, 0, -1):
            above = constants(runs[j - 1])
            n_a, eps_a, k_a, phase_a, _ = above
            n_b, eps_b, k_b, phase_b, sigma = below
            r_s = (k_a - k_b) / (k_a + k_b)
            eps_b_k_a = eps_b * k_a
            eps_a_k_b = eps_a * k_b
            r_p = (eps_b_k_a - eps_a_k_b) / (eps_b_k_a + eps_a_k_b)
            tau_s = 1 + r_s
            # transmission of the electric field from the magnetic field
            tau_p = (1 + r_p) * (n_a / n_b)
            if sigma > 0:
                (r_s, tau_s), (r_p, tau_p) = (
                    _rough_interface(r, tau, k_a, k_b, sigma)
                    for r, tau in ((r_s, tau_s), (r_p, tau_p))
                )
            denominator_s = 1 + r_s * X_s
            denominator_p = 1 + r_p * X_p
            t_s *= tau_s * phase_b / denominator_s
            t_p *= tau_p * phase_b / denominator_p
            X_s += r_s
            X_s /= denominator_s
            X_p += r_p
            X_p /= denominator_p
            if j > 1:
                # propagate to the top of the layer above
                propagation = phase_a * phase_a
                X_s *= propagation
                X_p *= propagation
            below = above

        R = np.zeros(shape + (2, 2), dtype=np.complex128)
        T = np.zeros_like(R)
        R[..., 0, 0], R[..., 1, 1] = X_s, X_p
        T[..., 0, 0], T[..., 1, 1] = t_s, t_p
        return R, R, T, T

    def _field_slabs(self, runs, cache=None):
        r"""linearly polarized modes :math:`(\sigma_d, \pi_d, \sigma_u, \pi_u)`
        of the homogeneous slabs in the sample frame and the interface
        matrices from the reflection coefficients :math:`r_j` and the
        transmission coefficients :math:`\tau_j` of the electric field of the
        recursion of :meth:`calc_jones_matrices`, including the roughness,

        .. math:: X_j = \frac{1}{t'_j} \begin{pmatrix} 1 & -r_j \\ -r_j & 1
            \end{pmatrix}, \quad t'_j = \frac{1 - r_j^2}{\tau_j}

        for each polarization, see
        :meth:`~udkm1Dsim.simulations.scattering.multilayer.MultilayerScattering._field_slabs`.
        The modes are normalized to the amplitude of their electric field."""
        k = self.experiment.k.magnitude[:, np.newaxis]
        k_y2 = self._in_plane_wavevector() ** 2
        slabs, interfaces, keys = [], [], []
        for i, (entry, count) in enumerate(runs):
            layer, strain, magnetization = entry
            key = (id(layer), self._parse_layer_inputs(layer, strain, magnetization)[0])
            n, eps, k_z, _, sigma = self._layer_constants(*entry, k, k_y2, cache)
            thickness = layer.structural.thickness.magnitude * (1 + key[1]) * count
            if i > 1 and key == keys[-1]:
                # identical layers have no interface and no roughness
                slabs[-1][2] += thickness
                continue
            q = k_z / k
            n = np.broadcast_to(n, q.shape)
            zero, one = np.zeros_like(q), np.ones_like(q)
            # rows (E_x, E_y, Z_0 H_x, Z_0 H_y) of the modes, where the normal
            # z of the sample frame points out of the sample, and the pi
            # polarization of the down modes is k x sigma as for the other
            # formalisms
            A = np.stack(
                [
                    np.stack([one, zero, one, zero], axis=-1),
                    np.stack([zero, -q / n, zero, q / n], axis=-1),
                    np.stack([zero, -n, zero, -n], axis=-1),
                    np.stack([-q, zero, q, zero], axis=-1),
                ],
                axis=-2,
            )
            if i > 0:
                n_a, eps_a, k_a = slabs[-1][4]
                r_s = (k_a - k_z) / (k_a + k_z)
                r_p = (eps * k_a - eps_a * k_z) / (eps * k_a + eps_a * k_z)
                tau_s = 1 + r_s
                tau_p = (1 + r_p) * (n_a / n)
                if sigma > 0:
                    (r_s, tau_s), (r_p, tau_p) = (
                        _rough_interface(r, tau, k_a, k_z, sigma)
                        for r, tau in ((r_s, tau_s), (r_p, tau_p))
                    )
                X = np.zeros(q.shape + (4, 4), dtype=np.complex128)
                for m, (r, tau) in enumerate(((r_s, tau_s), (r_p, tau_p))):
                    t_inv = tau / (1 - r**2)
                    X[..., m, m] = X[..., m + 2, m + 2] = t_inv
                    X[..., m, m + 2] = X[..., m + 2, m] = -r * t_inv
                interfaces.append(X)
            slabs.append(
                [
                    A,
                    np.stack([q, q, -q, -q], axis=-1),
                    0.0 if i == 0 else thickness,
                    eps[:, 0][:, np.newaxis, np.newaxis] * np.eye(3),
                    (n, eps, k_z),
                ]
            )
            keys.append(key)
        return slabs, interfaces

    def _incident_amplitudes(self, A, eps, b):
        """the linear modes of the superstrate are normalized to the
        amplitude of the electric field"""
        return np.broadcast_to(np.eye(2, dtype=np.complex128), b.shape + (2, 2)).copy()

    def calc_inhomogeneous_jones_matrices(self, strain_map, magnetization_map, temp_map=None):
        """calc_inhomogeneous_jones_matrices

        Calculates the Jones matrices of the sample structure for a block of
        delays of the ``strain_map`` at once, where the recursion runs over
        the layers for all delays, photon energies, and angles in parallel,
        and consecutive identical layers with the same strains for all delays
        of the block are handled at once. The magnetization is neglected.

        Args:
            strain_map (ndarray[float]): strain of every layer for each delay.
            magnetization_map (ndarray[float]): neglected magnetization of
                every layer for each delay.
            temp_map (ndarray[float], optional): temperature of every layer
                for each delay, which is reserved for the planned temperature
                dependence of the dielectric tensor. Defaults to None.

        Returns:
            (tuple):
            - *R (ndarray[complex])* - Jones matrix of the reflection of shape
              (D, M, N, 2, 2) for D delays.
            - *R_phi (ndarray[complex])* - the same Jones matrix for opposite
              magnetization.
            - *T (ndarray[complex])* - Jones matrix of the transmission.
            - *T_phi (ndarray[complex])* - the same Jones matrix for opposite
              magnetization.

        """
        strain_map = np.asarray(strain_map, dtype=float)
        if strain_map.shape[0] == 1:
            return super().calc_inhomogeneous_jones_matrices(
                strain_map, magnetization_map, temp_map
            )
        _, _, handles = self.S.layer_vectors
        superstrate, substrate = self._superstrate_and_substrate()
        # consecutive layers of the same handle with identical strains for all
        # delays share one entry, so that the recursion handles them at once,
        # see _layer_runs(), as there are no interfaces between them
        entries = []
        for i, handle in enumerate(handles):
            strains = strain_map[:, i]
            if entries and entries[-1][0] is handle and np.array_equal(entries[-1][1], strains):
                entries.append(entries[-1])
            else:
                entries.append((handle, strains, None))
        Ref, _, Trans, _ = self.calc_jones_matrices([superstrate] + entries + substrate, {})
        return Ref, Ref, Trans, Trans

    def _delay_block_size(self):
        """number of delays, which are calculated at once, for about 2^13
        elements per array, which keeps the arrays of the recursion in the
        CPU cache and results in several blocks for the progress bar and the
        parallel calculation"""
        return max(1, 2**13 // max(1, np.size(self.experiment.theta.magnitude)))


def _rough_interface(r, tau, k_a, k_b, sigma):
    r"""reflection and transmission coefficients of a rough interface of the
    roughness :math:`\sigma` between the normal wave-vector components
    :math:`k_a` above and :math:`k_b` below, as by the roughness matrices of
    the other formalisms, which multiply the interface matrix by
    :math:`n = \exp(-(k_b - k_a)^2 \sigma^2 / 2)` for the same and by
    :math:`p = \exp(-(k_b + k_a)^2 \sigma^2 / 2)` for the opposite direction
    of the modes, i.e. the factor of :cite:t:`nevot1980` for the reflection

    .. math:: \tilde{r} = r \, p / n = r \exp(-2 k_a k_b \sigma^2), \quad
        \tilde{\tau} = \tau \frac{n^2 - r^2 p^2}{n (1 - r^2)}"""
    n = np.exp(-((k_b - k_a) ** 2) * sigma**2 / 2)
    p = np.exp(-((k_b + k_a) ** 2) * sigma**2 / 2)
    return r * p / n, tau * (n**2 - r**2 * p**2) / (n * (1 - r**2))
