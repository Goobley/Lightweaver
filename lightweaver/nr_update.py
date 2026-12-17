import numpy as np

from ._renames import NR_DICT_KEY_RENAMES
from .atomic_set import lte_pops
from .atomic_table import PeriodicTable
from .deprecation import accepts_old_kwargs, remap_old_keys
from .utils import ExplodingMatrixError


@accepts_old_kwargs
def nr_post_update(
    self,
    fd_collision_rates=True,
    h_only=False,
    time_dependent_data=None,
    chunk_size=5,
    ng_update=None,
    extra_params=None,
):
    """
    Compute the Newton-Raphson terms for updating the electron density
    through charge conservation. Is attached to the Context object.

    Parameters
    ----------
    fd_collision_rates : bool, optional
        Whether to use a finite difference approximation to the collisional
        rates to find the population gradient WRT ne (default: True i.e. use
        finite-difference, if False, collisional rates are ignored for this
        process.)
    h_only : bool, optional
        Ignore atoms other than Hydrogen (the primary electron contributor)
        (default: False)
    time_dependent_data : dict, optional
        The presence of this argument indicates that the time-dependent
        formalism should be used. Should contain the keys 'dt' with a
        floating point timestep, and 'n_prev' with a list of population
        vectors from the start of the time integration step, in the order of
        the active atoms. This latter term can be obtained from the previous
        state provied by `Context.time_dep_update`.
    chunk_size : int, optional
        Not currently used.
    ng_update : bool, optional
        Whether to apply Ng Acceleration (default: None, to apply automatic
        behaviour), will only accelerate if the counter on the Ng accelerator
        has seen enough steps since the previous acceleration (set in Context
        initialisation).
    extra_params : dict, optional
        Dict of extra parameters to be converted through the
        `dict2ExtraParams` function and passed onto the C++ core.
    Returns
    -------
    dpops : float
        The maximum relative change of any of the NLTE populations in the
        atmosphere.
    """
    if self.active_atoms[0].element != PeriodicTable[1]:
        raise ValueError('Calling nr_post_update without Hydrogen active.')

    if ng_update is None:
        ng_update = self.conserve_charge

    atoms, dC, backgroundNe = nr_system_inputs(self, fd_collision_rates, h_only)
    neStart = np.copy(self.atmos.ne)

    if time_dependent_data is not None:
        time_dependent_data = remap_old_keys(
            time_dependent_data, stacklevel=3, renames=NR_DICT_KEY_RENAMES
        )
    self._nr_post_update_impl(
        atoms,
        dC,
        backgroundNe,
        time_dependent_data=time_dependent_data,
        chunk_size=chunk_size,
        extra_params=extra_params,
    )
    self.eq_pops.update_lte_atoms_hmin_pops(self.atmos.py_atmos, conserve_charge=False, quiet=True)

    if ng_update:
        update = self.rel_diff_ng_accelerate()
    else:
        update = self.rel_diff_pops()
    neDiff = np.abs((np.asarray(self.atmos.ne) - neStart) / np.asarray(self.atmos.ne))
    neDiffMaxIdx = neDiff.argmax()
    neDiffMax = neDiff[neDiffMaxIdx]
    update.updated_ne = True
    update.dne_max = neDiffMax
    update.dne_max_idx = neDiffMaxIdx
    return update


def nr_system_inputs(ctx, fd_collision_rates=True, h_only=False):
    """
    The inputs of the charge conservation system at the current state: the atoms
    it updates, the finite-difference derivative of their collisional rates with
    respect to ne, and the electron density contributed by all other species.

    Parameters
    ----------
    ctx : Context
        The context.
    fd_collision_rates : bool, optional
        Whether to compute the collisional rate derivatives (default: True).
    h_only : bool, optional
        Whether only hydrogen takes part (default: False).

    Returns
    -------
    atoms : list of LwAtom
        The atoms of the system, in order.
    dC : list of np.ndarray
        The derivatives of the collisional rates [Nlevel, Nlevel, Nspace] of
        each atom.
    backgroundNe : np.ndarray
        The electron density from the other species [Nspace].
    """
    atoms = ctx.active_atoms[:1] if h_only else ctx.active_atoms
    crswVal = ctx.crsw_callback.val

    rad_set = ctx.kwargs['spect'].rad_set
    if h_only:
        backgroundAtoms = [model for model in rad_set if model.element != PeriodicTable[1]]
    else:
        backgroundAtoms = rad_set.detailed_atoms + rad_set.passive_atoms

    backgroundNe = np.zeros_like(ctx.atmos.ne)
    for atomModel in backgroundAtoms:
        lteStages = np.array([l.stage for l in atomModel.levels])
        atom = ctx.eq_pops.atomic_pops[atomModel.element]
        backgroundNe += (lteStages[:, None] * atom.n[:, :]).sum(axis=0)

    neStart = np.copy(ctx.atmos.ne)

    dC = []
    if fd_collision_rates:
        for atom in atoms:
            # NOTE(cmo): atom.C should be restored to a version with 0 diagonal
            # to keep the PRD depopulation rate correct.
            Centry = np.copy(atom.C)
            atom.compute_collisions(fill_diagonal=True)
            Cprev = np.copy(atom.C)
            pertSize = 1e-4
            pert = neStart * pertSize
            ctx.atmos.ne[:] += pert
            nStarPrev = np.copy(atom.n_star)
            atom.n_star[:] = lte_pops(
                atom.atomic_model, ctx.atmos.temperature, ctx.atmos.ne, atom.n_total
            )
            atom.compute_collisions(fill_diagonal=True)
            ctx.atmos.ne[:] = neStart
            atom.n_star[:] = nStarPrev
            dC.append(crswVal * (atom.C - Cprev) / pert)
            # Restore original C.
            atom.C[:] = Centry
    return atoms, dC, backgroundNe


def nr_pressure_system(ctx, atoms, dC, background_ne):  # noqa: N803
    """
    Construct the Newton-Raphson system for charge and pressure conservation,
    modifying that of `nr_post_update`. Hydrogen's population conservation
    equation is replaced by a pressure conservation equation, and all other
    conservation equations gain a scaling off of H.

    Parameters
    ----------
    ctx : Context
        The context.
    atoms, dC, background_ne
        The inputs of the system (see `nr_system_inputs`).

    Returns
    -------
    jacobian : np.ndarray
        [Neqn, Neqn, Nspace] (laid out as Gamma), with unknowns [n of each
        atom in turn, ne].
    rhs : np.ndarray
        [Neqn, Nspace] -F such that the update d is the solution of jacobian d =
        rhs at each depth.
    """
    if np.max(np.abs(np.asarray(atoms[0].n_total) / ctx.atmos.nh_tot - 1.0)) > 1e-5:
        raise ValueError('nh_tot was changed without scaling n_total for the other species.')
    # NOTE(cmo): Number of equations in the charge conservation system
    Neqn = sum(a.n.shape[0] for a in atoms) + 1
    charge = Neqn - 1
    Nh = atoms[0].n.shape[0]
    # NOTE(cmo): H's population conservation row, replaced by the pressure equation.
    pressure = Nh - 1
    Nspace = np.asarray(ctx.atmos.ne).shape[0]
    jacobian = np.zeros((Neqn, Neqn, Nspace))
    rhs = np.zeros((Neqn, Nspace))
    ctx.nr_system(atoms, dC, background_ne, jacobian, rhs)

    nh_tot = np.asarray(ctx.atmos.nh_tot)
    ne = np.asarray(ctx.atmos.ne)
    abundance = ctx.eq_pops.abundance.total_abundance

    # NOTE(cmo): Set up the conservation row for each atom, with pressure
    # changes being mediated through changes in nh_tot = sum(n_H)
    start = Nh
    for atom in atoms[1:]:
        Nlevel = atom.n.shape[0]
        row = start + Nlevel - 1
        jacobian[row, :] = 0.0
        jacobian[row, start : start + Nlevel] = 1.0
        jacobian[row, :Nh] = -np.asarray(atom.n_total) / nh_tot
        start += Nlevel

    # NOTE(cmo): In the charge conservation equation, nh_tot scaling of
    # background_ne needs to be added to H's contribution.
    jacobian[charge, :Nh] = (
        -np.asarray(atoms[0].stages)[:, None] - (background_ne / nh_tot)[None, :]
    )

    # NOTE(cmo): H's conservation row is replaced by the pressure equation: A
    # sum(n_H) + ne = n_target.
    jacobian[pressure, :] = 0.0
    jacobian[pressure, :Nh] = abundance
    jacobian[pressure, charge] = 1.0
    nh_tot_h = np.asarray(atoms[0].n).sum(axis=0)
    rhs[pressure] = -(abundance * nh_tot_h + ne - ctx.pressure_target)
    return jacobian, rhs


def refresh_profiles(ctx):
    """
    Recompute the line profiles (and flag the PRD gII as stale).
    """
    ctx.compute_profiles()
    for atom in ctx.active_atoms + ctx.detailed_atoms:
        for t in atom.trans:
            t.recompute_gII()


def nr_pressure_post_update(ctx, fd_collision_rates=True, h_only=False, ng_update=None):
    """
    Compute Newton-Raphson update of charge and pressure conservation. Is attached to the context. Updates the profiles after each step.

    Parameters
    ----------
    ctx : Context
        The context.
    fd_collision_rates : bool, optional
        Whether to use a finite difference approximation to the collisional
        rates to find the population gradient WRT ne (default: True i.e. use
        finite-difference, if False, collisional rates are ignored for this
        process.)
    h_only : bool, optional
        Whether to ignore atoms other than H in this system (default: False).
    ng_update : bool, optional
        Whether to apply Ng Acceleration (default: None, to apply automatic
        behaviour), as for `nr_post_update`.

    Returns
    -------
    update : IterationUpdate
        The changes of the populations, ne, and nh_tot.
    """
    if ctx.active_atoms[0].element != PeriodicTable[1]:
        raise ValueError('Calling nr_pressure_post_update without Hydrogen active.')
    if ng_update is None:
        ng_update = ctx.conserve_charge

    atoms, dC, background_ne = nr_system_inputs(ctx, fd_collision_rates, h_only)
    jacobian, rhs = nr_pressure_system(ctx, atoms, dC, background_ne)
    try:
        # NOTE(cmo): Batched over depth (the leading axis for solve).
        d = np.linalg.solve(np.moveaxis(jacobian, 2, 0), rhs.T[..., None])[..., 0].T
    except np.linalg.LinAlgError:
        raise ExplodingMatrixError('Singular Matrix') from None

    atmos = ctx.atmos
    ne = np.asarray(atmos.ne)
    nh_tot = np.asarray(atmos.nh_tot)
    start = 0
    for atom in atoms:
        Nlevel = atom.n.shape[0]
        atom.n[...] += d[start : start + Nlevel]
        start += Nlevel
    new_ne = ne + d[start]
    # NOTE(cmo): nh_tot is tied to the H level populations.
    new_nh_tot = np.asarray(atoms[0].n).sum(axis=0) / ctx.eq_pops.abundance[atoms[0].element]

    if np.any(new_ne <= 0.0) or np.any(new_nh_tot <= 0.0):
        raise ValueError('Charge and pressure conservation drove ne or nh_tot non-positive.')

    ratio = new_nh_tot / nh_tot
    for atom in ctx.active_atoms:
        if not any(atom is a for a in atoms):
            atom.n[...] *= ratio[None, :]
    dne = np.abs(d[start] / new_ne)
    dnh = np.abs((new_nh_tot - nh_tot) / new_nh_tot)
    ne[:] = new_ne
    nh_tot[:] = new_nh_tot

    ctx.eq_pops.update_lte_atoms_hmin_pops(
        atmos.py_atmos, conserve_charge=False, update_totals=True, quiet=True
    )
    refresh_profiles(ctx)

    if ng_update:
        update = ctx.rel_diff_ng_accelerate()
    else:
        update = ctx.rel_diff_pops()
    ne_idx = int(np.argmax(dne))
    nh_idx = int(np.argmax(dnh))
    update.updated_ne = True
    update.dne_max = float(dne[ne_idx])
    update.dne_max_idx = ne_idx
    update.updated_nh_tot = True
    update.dnh_tot_max = float(dnh[nh_idx])
    update.dnh_tot_max_idx = nh_idx
    return update
