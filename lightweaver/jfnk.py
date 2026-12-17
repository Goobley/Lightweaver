from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple

import numpy as np

from .iteration_update import IterationUpdate
from .nr_update import nr_pressure_system, nr_system_inputs, refresh_profiles

if TYPE_CHECKING:
    from . import Context


@dataclass
class JfnkOptions:
    """
    Options for the JFNK iteration in `iterate_ctx_se`.

    Attributes
    ----------
    switch_change : float
        The maximum relative population change of a MALI iteration below which
        Newton iterations take over (default: 0.1).
    krylov_max : int
        The maximum Krylov basis size, i.e. the maximum number of extra formal
        solutions per Newton step. Often denoted e.g. GMRES(15) (default: 15).
        If the basis is too small, the linear solve may fail to reduce the
        residual sufficiently and fall back to MALI.
    eta_max : float
        The maximum relative tolerance of the linear solve (forcing term)
        (default: 0.1).
    ew_gamma : float
        The gamma of the Eisenstat-Walker (choice 2) forcing term,
        eta = gamma (|r_k| / |r_k-1|)^2 (default: 0.9).
    fd_step : float
        The finite-difference step, as the largest relative change of any
        population (or the electron density) in a Jacobian-vector product
        (default: 1e-4). This seems quite robust to step sizes in double
        precision.
    clamp : float
        A Newton step never reduces a population (or the electron density)
        below this fraction of its value (default: 0.1).
        Where the clamp is active, all populations are replaced with a basic MALI step.
    fallback_residual : float
        If the relative residual of the linear solve is above this, the MALI
        step is taken instead (default: 0.5).
    consecutive_mali_fallbacks : int
        Revert to MALI after this many consecutive linear solve fallbacks
        everywhere (default: 3, 0 disables).
    iteration_stall_length : int
        Revert to MALI if the smallest preconditioned residual ||M^-1 F|| of the
        last n Newton steps is not at least 2x smaller than the smallest prior
        to these these (default: 10, 0 disables).
    j_update : str
        How the background-scattering J is updated. Because it is frozen during
        each Newton step, it receives a lot fewer Lambda iterations than in a
        traditional MALI solve. For minimal extra cost we can use an approximate
        lambda operator to accelerate it ('ali'), or leave it as lambda
        iteration ('lambda_iterate').  (default: 'ali').
    prd_sub_iter : int
        Number of PRD sub-iterations to take between Newton steps. These are always taken, with no early exit. Must be at least 2. (default: 3).
    prd_anderson : int
        When PRD is enabled, rho is frozen for each Newton step, and updated
        between Newton steps. The goal is to "fully converge" rho in between
        each Newton step. This can be accelerated by Anderson acceleration
        across the PRD scattering sub-iterations. This variable represents the
        maximum memory of the Anderson acceleration (the number of differences
        kept). History is cleared each Newton step, and largest useful value is
        prd_sub_iter - 1. (default: 2, 0 disables Anderson acceleration).
    prd_anderson_restart : float
        Clear the Anderson history if PRD rho changes by more than this in a sub-iteration to prevent it from blowing up convergence with extrapolation. (default: 0.3).
    """

    switch_change: float = 0.1
    krylov_max: int = 15
    eta_max: float = 0.1
    ew_gamma: float = 0.9
    fd_step: float = 1e-4
    clamp: float = 0.1
    fallback_residual: float = 0.5
    consecutive_mali_fallbacks: int = 3
    iteration_stall_length: int = 10
    j_update: str = 'ali'
    prd_sub_iter: int = 3
    prd_anderson: int = 2
    prd_anderson_restart: float = 0.3

    def __post_init__(self):
        if self.j_update not in ('ali', 'lambda_iterate'):
            raise ValueError(f"j_update must be 'ali' or 'lambda_iterate', not {self.j_update!r}.")
        if self.consecutive_mali_fallbacks < 0 or self.iteration_stall_length < 0:
            raise ValueError('consecutive_mali_fallbacks and iteration_stall_length must be >= 0.')
        if self.prd_anderson < 0:
            raise ValueError(f'prd_anderson must be >= 0, not {self.prd_anderson}.')
        if self.prd_sub_iter < 2:
            raise ValueError(
                f'prd_sub_iter must be >= 2 (a single PRD sub-iteration per Newton step '
                f'can diverge), not {self.prd_sub_iter}.'
            )


class AndersonAcceleration:
    """
    Undamped Anderson acceleration of the PRD fixed-point iteration rho = P(x,
    rho), at fixed populations x. With rho_i as the rho used in iteration i, and
    P_i = P(x, rho_i). The residuals are f_i = P_i - rho_i. From the last m + 1
    pairs (rho_i, P_i), the next rho is rho_next = P_k - dP gamma, where gamma
    minimises the least squares problem |f_k - dF gamma| and dF and dP are the
    differences between successive f_i and p_i.  Starts to accelerate following
    the 2nd iteration.

    Only the differences dF and dP (m rows each, one difference per row) and
    the latest f and P are stored, i.e. 2m + 2 vectors, updated in place. The
    differences are held in a ring buffer as in the Ng implementation.

    Parameters
    ----------
    m : int
        The maximum number of differences kept (the history spans up to
        m + 1 iterations).
    """

    def __init__(self, m: int):
        self.m = m
        self.reset()

    def reset(self):
        """
        Clear the history.
        """
        self.dF: Optional[np.ndarray] = None
        self.dP: Optional[np.ndarray] = None
        self.f_prev: Optional[np.ndarray] = None
        self.p_prev: Optional[np.ndarray] = None
        # NOTE(cmo): Number of differences stored
        self.n_diff = 0
        # NOTE(cmo): Next slot is n_taken % self.m
        self.n_taken = 0

    def __call__(self, rho: np.ndarray, p: np.ndarray) -> np.ndarray:
        """
        Return the rho to use in the next iteration, from rho, the rho used in
        the latest one, and p = P(x, rho), the rho it produced (flattened to 1D
        arrays).
        """
        f = p - rho
        if self.f_prev is None:
            self.f_prev = f
            self.p_prev = np.copy(p)
            return p

        if self.dF is None:
            self.dF = np.empty((self.m, f.shape[0]))
            self.dP = np.empty((self.m, f.shape[0]))
        slot = self.n_taken % self.m
        np.subtract(f, self.f_prev, out=self.dF[slot])
        np.subtract(p, self.p_prev, out=self.dP[slot])
        self.n_taken += 1
        self.n_diff = min(self.n_diff + 1, self.m)
        self.f_prev[...] = f
        self.p_prev[...] = p

        rows = self.n_diff
        gamma = np.linalg.lstsq(self.dF[:rows].T, f, rcond=None)[0]
        return p - gamma @ self.dP[:rows]


def dot(a: np.ndarray, b: np.ndarray) -> float:
    """
    The inner product of two arrays, avoiding BLAS and its potential threads.
    """
    return float(np.sum(a * b))


def norm(a: np.ndarray) -> float:
    """
    The 2-norm of an array.
    """
    return np.sqrt(dot(a, a))


def arnoldi_step(
    op: Callable[[np.ndarray], np.ndarray],
    V: List[np.ndarray],  # noqa: N803
    H: np.ndarray,  # noqa: N803
    k: int,
):
    """
    The k+1th step of the Arnoldi process using modified Gram-Schmidt.
    Extend the orthonormal Krylov basis V (of length k + 1) by one vector, and fill column k of the Hessenberg matrix H, so that A V_k = V_k+1 H. Both are updated in place.
    """
    w = op(V[k])
    for i in range(k + 1):
        H[i, k] = dot(w, V[i])
        w = w - H[i, k] * V[i]
    H[k + 1, k] = norm(w)
    # NOTE(cmo): A zero norm means we got no new orthogonal information for V,
    # so extend it with a 0 vector to keep shapes consistent.
    V.append(w / H[k + 1, k] if H[k + 1, k] > 0.0 else np.zeros_like(w))


def givens(a: float, b: float) -> Tuple[float, float, float]:
    """
    The Givens rotation (c, s) taking the pair (a, b) to (r, 0), and r.
    """
    r = np.hypot(a, b)
    return a / r, b / r, r


def apply_givens(c: float, s: float, a: float, b: float) -> Tuple[float, float]:
    """
    Apply the Givens rotation (c, s) to the pair (a, b).
    """
    return c * a + s * b, -s * a + c * b


def back_substitute(R: np.ndarray, g: np.ndarray) -> np.ndarray:  # noqa: N803
    """
    Solve R y = g for upper triangular R. This is only for the small Hessenberg matrix.
    """
    n = g.shape[0]
    y = np.zeros(n)
    for i in range(n - 1, -1, -1):
        y[i] = (g[i] - R[i, i + 1 :] @ y[i + 1 :]) / R[i, i]
    return y


@dataclass
class GmresResult:
    """
    Result of `gmres`.

    Attributes
    ----------
    iterations : int
        The number of applications of the operator.
    rel_residual : float
        The GMRES estimate of the relative residual, |b - A x| / |b|.
    """

    iterations: int
    rel_residual: float


def gmres(
    op: Callable[[np.ndarray], np.ndarray],
    b: np.ndarray,
    tol: float,
    max_iter: int,
    on_iter: Optional[Callable[[int, float], None]] = None,
) -> Tuple[np.ndarray, GmresResult]:
    """
    Solve A x = b by GMRES from x = 0, as a single cycle, using modified Gram-Schmidt Arnoldi with Givens rotations for conversion of the Hessenberg to upper-triangular, stopping at |b - A x| <= tol |b|, or after max_iter applications of A.
    Preconditioning is anticipated to be pre-applied, i.e. pass M^-1 b for `b` and have `op` apply M^-1 A.

    Parameters
    ----------
    op : callable
        op(v) returns A v, of the same shape as v.
    b : np.ndarray
        The right-hand side (any shape).
    tol : float
        The relative residual tolerance.
    max_iter : int
        The maximum number of applications of A (Krylov basis size).
    on_iter : callable, optional
        on_iter(k, rel_residual), called after each application.

    Returns
    -------
    x : np.ndarray
        The solution, shaped as b.
    result : GmresResult
        The number of iterations and the estimated relative residual.
    """
    if max_iter < 1:
        raise ValueError(f'max_iter must be at least 1, not {max_iter}.')

    x = np.zeros_like(b)
    beta = norm(b)
    if beta == 0.0:
        return x, GmresResult(iterations=0, rel_residual=0.0)

    # NOTE(cmo): V: orthonormal basis of the Krylov space.
    # H: the Hessenberg matrix (A V_k = V_k+1 H), reduced to upper triangular by
    # the Givens rotations (cs, sn) each iteration.
    # g: the rotated right-hand side whose last entry is the residual norm.
    # This directly follows the textbook gmres
    V = [b / beta]
    H = np.zeros((max_iter + 1, max_iter))
    cs = np.zeros(max_iter)
    sn = np.zeros(max_iter)
    g = np.zeros(max_iter + 1)
    g[0] = beta
    rel = 1.0
    for k in range(max_iter):
        # NOTE(cmo): Get the next direction in the Krylov basis and update the Hessenberg matrix
        arnoldi_step(op, V, H, k)
        # NOTE(cmo): Apply the previous rotations to the new column, then zero
        # its subdiagonal with a new one, which also rotates g.
        for i in range(k):
            H[i, k], H[i + 1, k] = apply_givens(cs[i], sn[i], H[i, k], H[i + 1, k])
        cs[k], sn[k], H[k, k] = givens(H[k, k], H[k + 1, k])
        H[k + 1, k] = 0.0
        g[k], g[k + 1] = apply_givens(cs[k], sn[k], g[k], 0.0)
        rel = abs(g[k + 1]) / beta

        if on_iter is not None:
            on_iter(k + 1, rel)
        if rel <= tol:
            break
    # NOTE(cmo): k is the iteration index, so we have k + 1 iterations done
    n = k + 1

    # NOTE(cmo): The result x = V y, with H y = g (now H is upper triangular).
    y = back_substitute(H[:n, :n], g[:n])
    for i in range(n):
        x += y[i] * V[i]
    return x, GmresResult(iterations=n, rel_residual=rel)


class JfnkSolver:
    """
    Use Jacobian-Free Newton-Krylov to solve a context towards convergence. See
    `iterate_ctx_se` for how it integrates with the main solver loop. Each step
    is `begin_step`, then `newton_step`.

    The unknowns u are the population fractions of the active atoms and, with
    charge conservation, the local relative electron density (with pressure
    conservation, nh_tot is constrained by the H level populations). Each vector
    is stored as one array [Nunknown, Nspace].

    Without charge conservation, each atom's residual is F = Gamma x, with x = n
    / n_total, with the equation of the most populated level (at the start of
    the step) replaced by sum(x) - 1 as usual. The preconditioning matrix M is
    then simply the block-diagonal MALI SE matrix.
    With charge conservation, the residual of the atoms solved by
    `nr_post_update` and of ne is that of the Newton-Raphson charge conservation
    system, and M its Jacobian (as assembled for `nr_post_update` in the MALI
    case). In case of `nr_h_only`, other any other active atoms are treated
    without charge conservation. With pressure conservation (a Context with
    `conserve_pressure`), the total particle density A nh_tot + ne (A the total
    abundance) is held at `Context.pressure_target`.
    This is provided nominally for Promweaver, though I'm sure other uses are
    available.

    With charge and/or pressure conservation background opacities are frozen (as
    in Lw MALI),but LTE fractions and H- populations are updated. When solving
    for pressure conservation, the line profiles are updated for each Newton
    step.  Similarly, with PRD, rho is frozen within each Newton step, and only
    updated between them, where we attempt to converge rho to close to its true
    fixed point.

    Parameters
    ----------
    ctx : Context
        The context to iterate.
    options : JfnkOptions, optional
        The iteration options.
    extra_params : dict, optional
        Extra parameters for the formal solution of each Newton step. (default:
        None)
    jacobian_extra_params : dict, optional
        Extra parameters for the formal solutions (at frozen J) of the
        Jacobian-vector products. (default: None)
    prd : bool, optional
        Whether we are in a PRD solve, updating rho after each Newton step
        (default: False).
    """

    def __init__(
        self,
        ctx: 'Context',
        options: Optional[JfnkOptions] = None,
        extra_params: Optional[dict] = None,
        jacobian_extra_params: Optional[dict] = None,
        prd: bool = False,
    ):
        self.ctx = ctx
        self.opts = options if options is not None else JfnkOptions()
        self.extra_params = extra_params
        self.jacobian_extra_params = jacobian_extra_params
        self.conserve_charge = bool(ctx.conserve_charge)

        self.atoms = list(ctx.active_atoms)
        self.n_level = [atom.n.shape[0] for atom in self.atoms]
        self.offsets = np.concatenate([[0], np.cumsum(self.n_level)]).astype(np.int64)
        self.Nspace = self.atoms[0].n.shape[1]

        self.conserve_pressure = bool(ctx.conserve_pressure)
        if self.conserve_pressure and not self.conserve_charge:
            raise ValueError('Pressure conservation needs charge conservation.')
        # NOTE(cmo): Row of ne in the state vector (after all the atomic populations).
        self.ne_row = int(self.offsets[-1])
        self.n_unknown = self.ne_row + int(self.conserve_charge)

        # NOTE(cmo): Which atom indicies to use the Newton-Raphson charge
        # conservation residual (even if charge conservation is enabled, it may
        # only be for H).
        if self.conserve_charge:
            nr_atoms, _, _ = nr_system_inputs(ctx, fd_collision_rates=False, h_only=ctx.nr_h_only)
            self.nr_atom_idxs = [self.atom_index(a) for a in nr_atoms]
        else:
            self.nr_atom_idxs = []
        self.se_atom_idxs = [i for i in range(len(self.atoms)) if i not in self.nr_atom_idxs]

        # NOTE(cmo): Angle-averaged ALO used for background scattering J.
        self.psi_bar = np.zeros(ctx.spect.J.shape) if self.opts.j_update == 'ali' else None

        # NOTE(cmo): Generate a flat list of prd transitions across all active atoms
        self.prd_trans = []
        if prd:
            for a in self.atoms:
                for t in a.trans:
                    try:
                        t.rho_prd
                    except AttributeError:
                        continue
                    self.prd_trans.append(t)
        self.rho_accel = None
        if len(self.prd_trans) > 0 and self.opts.prd_anderson > 0:
            self.rho_accel = AndersonAcceleration(self.opts.prd_anderson)

        self.prev_res_norm = -1.0
        self.prev_eta = self.opts.eta_max
        self.num_newton = 0
        self.num_krylov = 0
        self.num_fallback = 0
        self.num_substituted = 0

        self.res_norms: List[float] = []
        self.fallbacks: List[bool] = []

    def atom_index(self, atom) -> int:
        for i, a in enumerate(self.atoms):
            if a is atom:
                return i
        raise ValueError('Newton-Raphson atom not active.')

    def atom_rows(self, i: int) -> slice:
        return slice(self.offsets[i], self.offsets[i + 1])

    def snapshot(self):
        """
        The state that a residual evaluation modifies: populations, ne, Gamma
        and C of the active atoms, and the LTE populations (n_star of every
        species) and H- populations. We could probably get away with a smaller
        set, but this works.
        """
        ctx = self.ctx
        snap = {
            'n': [np.copy(a.n) for a in self.atoms],
            'Gamma': [np.copy(a.Gamma) for a in self.atoms],
            'C': [np.copy(a.C) for a in self.atoms],
        }
        if self.conserve_charge:
            eq_pops = ctx.eq_pops
            snap['ne'] = np.copy(ctx.atmos.ne)
            snap['n_star'] = [np.copy(a.n_star) for a in eq_pops.atomic_pops]
            snap['hmin'] = np.copy(eq_pops.hmin_pops)
        if self.conserve_pressure:
            snap['nh_tot'] = np.copy(ctx.atmos.nh_tot)
            snap['n_total'] = [np.copy(a.n_total) for a in ctx.eq_pops.atomic_pops]
        return snap

    def restore(self, snap):
        """
        Reset the simulation state to the provided snapshot `snap`.
        """
        for i, a in enumerate(self.atoms):
            a.n[...] = snap['n'][i]
            a.Gamma[...] = snap['Gamma'][i]
            a.C[...] = snap['C'][i]
        if self.conserve_charge:
            eq_pops = self.ctx.eq_pops
            self.ctx.atmos.ne[:] = snap['ne']
            for a, n_star in zip(eq_pops.atomic_pops, snap['n_star']):
                a.n_star[...] = n_star
            eq_pops.hmin_pops[...] = snap['hmin']
        if self.conserve_pressure:
            self.ctx.atmos.nh_tot[:] = snap['nh_tot']
            for a, n_total in zip(self.ctx.eq_pops.atomic_pops, snap['n_total']):
                a.n_total[...] = n_total

    def n_total(self) -> List[np.ndarray]:
        return [np.asarray(a.n_total) for a in self.atoms]

    def compute_scale(self) -> np.ndarray:
        """
        The scale of each unknown [Nunknown, Nspace] (n_total of each atom, ne
        at the start of the step with charge conservation).
        """
        scale = np.empty((self.n_unknown, self.Nspace))
        for i, nt in enumerate(self.n_total()):
            scale[self.atom_rows(i)] = nt[None, :]
        if self.conserve_charge:
            scale[self.ne_row] = self.base['ne']
        return scale

    def state(self, snap) -> np.ndarray:
        """
        Convert a snapshot `snap` to a state vector (unscaled).
        """
        u = np.empty((self.n_unknown, self.Nspace))
        for i in range(len(self.atoms)):
            u[self.atom_rows(i)] = snap['n'][i]
        if self.conserve_charge:
            u[self.ne_row] = snap['ne']
        return u

    def set_state(self, alpha: float, v: np.ndarray, clamp: float = 0.0):
        """
        Set the state for a solve u = max(u_base + alpha v scale, clamp u_base),
        with v in scaled units.  With charge conservation, the LTE populations
        (and n_star of the active atoms) are updated for the new ne (and, with
        pressure conservation nh_tot is set to sum(n_H)).
        """
        u = np.maximum(self.u_base + alpha * v * self.scale, clamp * self.u_base)
        for i, a in enumerate(self.atoms):
            a.n[...] = u[self.atom_rows(i)]
        if self.conserve_pressure:
            self.ctx.atmos.nh_tot[:] = self.nh_tot(u)
        if self.conserve_charge:
            self.ctx.atmos.ne[:] = u[self.ne_row]
            self.ctx.eq_pops.update_lte_atoms_hmin_pops(
                self.ctx.atmos.py_atmos,
                conserve_charge=False,
                update_totals=self.conserve_pressure,
                quiet=True,
            )
        return u

    def nr_charge_rows(self) -> np.ndarray:
        """
        The state-vector row of each unknown of the charge (and pressure)
        conservation Newton-Raphson system.
        """
        rows = [np.arange(self.offsets[i], self.offsets[i + 1]) for i in self.nr_atom_idxs]
        rows.append([self.ne_row])
        return np.concatenate(rows)

    def nh_tot(self, u: np.ndarray) -> np.ndarray:
        """
        sum(n_H) (unscaled).
        """
        return u[self.atom_rows(0)].sum(axis=0)

    def residual(self) -> np.ndarray:
        """
        The residual at the current state, from the current Gamma
        [Nunknown, Nspace].
        """
        ctx = self.ctx
        F = np.zeros((self.n_unknown, self.Nspace))
        n_total = self.n_total()
        # NOTE(cmo): Over the non-NR atoms
        for i in self.se_atom_idxs:
            a = self.atoms[i]
            x = np.asarray(a.n) / n_total[i][None, :]
            # NOTE(cmo): Gamma.x at each depth
            Fa = np.einsum('ijk,jk->ik', np.asarray(a.Gamma), x)
            elim = self.i_elim[i]
            Fa[elim, np.arange(self.Nspace)] = x.sum(axis=0) - 1.0
            F[self.atom_rows(i)] = Fa

        if self.conserve_charge:
            nr_atoms = [self.atoms[i] for i in self.nr_atom_idxs]
            _, _, background_ne = nr_system_inputs(
                ctx, fd_collision_rates=False, h_only=ctx.nr_h_only
            )
            if self.conserve_pressure:
                # NOTE(cmo): H's population conservation row is now the pressure equation.
                _, rhs = nr_pressure_system(ctx, nr_atoms, [], background_ne)
            else:
                Neqn = sum(self.n_level[i] for i in self.nr_atom_idxs) + 1
                dF = np.zeros((Neqn, Neqn, self.Nspace))
                rhs = np.zeros((Neqn, self.Nspace))
                ctx.nr_system(nr_atoms, [], background_ne, dF, rhs)
            # NOTE(cmo): rhs is -F of the Newton-Raphson system
            F[self.nr_charge_rows()] = -rhs

        return F

    def setup_preconditioner(self):
        """
        Assemble the preconditioner (M) at the base state (from Gamma), acting
        on the scaled unknonwn vector, so that it has the right scale for the
        GMRES in scaled units. In practice, in SE M is per atom
        (self.se_precon), and for the whole system in the usual NR case. M is
        transposed from Gamma s.t. we can use np.linalg.solve in a batched way
        (depth first).
        """
        ctx = self.ctx
        self.se_precon = {}
        for i in self.se_atom_idxs:
            a = self.atoms[i]
            M = np.moveaxis(np.asarray(a.Gamma), 2, 0).copy()
            # NOTE(cmo): set the i_elim row at each depth (np advanced indexing
            # -- paired element by element)
            M[np.arange(self.Nspace), self.i_elim[i], :] = 1.0
            self.se_precon[i] = M

        if self.conserve_charge:
            nr_atoms, dC, background_ne = nr_system_inputs(
                ctx, fd_collision_rates=True, h_only=ctx.nr_h_only
            )
            if self.conserve_pressure:
                # NOTE(cmo): M is simply the local NR Jacobian.
                dF, _ = nr_pressure_system(ctx, nr_atoms, dC, background_ne)
            else:
                Neqn = sum(self.n_level[i] for i in self.nr_atom_idxs) + 1
                dF = np.zeros((Neqn, Neqn, self.Nspace))
                rhs = np.zeros((Neqn, self.Nspace))
                ctx.nr_system(nr_atoms, dC, background_ne, dF, rhs)
            # NOTE(cmo): [Nspace, Neqn, Neqn] for the batched solve, as for Gamma.
            self.nr_precon = np.moveaxis(dF, 2, 0).copy()
            # NOTE(cmo): The Newton-Raphson system acts on unscaled unknowns,
            # thus it must be scaled to work with the scaled unknown vector.
            # That means scaling its columns. This is only needed for the NR
            # regions, as MALI is linear with scale set only by the conservation
            # equation (as the preconditioner is per-element in MALI).
            self.nr_precon *= self.scale[self.nr_charge_rows()].T[:, None, :]

    def precondition(self, res: np.ndarray) -> np.ndarray:
        """
        Apply M^-1 to res (as residual) in scaled units. This is done by solving
        M x = res, as x must be M^-1 res. This is applied separately to the
        different chunks of the problem.
        """
        result = np.empty_like(res)
        for i in self.se_atom_idxs:
            rows = self.atom_rows(i)
            # NOTE(cmo): res is [Nlevel, Nspace], but solve batches over the
            # left axes. As of numpy 2.0 broadcasting rules, res needs to be
            # [Nspace, Nlevel, 1] for batching, which we then index away again.
            result[rows] = np.linalg.solve(self.se_precon[i], res[rows].T[..., None])[..., 0].T
        if self.conserve_charge:
            rows = self.nr_charge_rows()
            result[rows] = np.linalg.solve(self.nr_precon, res[rows].T[..., None])[..., 0].T
        return result

    def evaluate(self, alpha: float, v: np.ndarray) -> np.ndarray:
        """
        The residual at u_base + alpha v (scaled units), by a formal solution at
        frozen J. The unperturbed state is restored afterwards.
        """
        self.set_state(alpha, v)
        self.ctx.formal_sol_gamma_matrices(
            fix_collisional_rates=not self.conserve_charge,
            frozen_radiation=True,
            extra_params=self.jacobian_extra_params,
        )
        F = self.residual()
        self.restore(self.base)
        return F

    def apply(self, v: np.ndarray, h: Optional[float] = None) -> np.ndarray:
        """
        M^-1 J v, with J v from a one-sided finite difference with relative
        perturbation size h (relative to the base state) (default h: `fd_step`).
        """
        if h is None:
            h = self.opts.fd_step
        # NOTE(cmo): Compute the step size eps s.t. eps v scale is a
        # maximum relative perturbation of size h against u_base
        eps = h / np.max(np.abs(v * self.scale / self.u_base))
        F = self.evaluate(eps, v)
        return self.precondition((F - self.F0) / eps)

    def pops_update(self, du: np.ndarray, u: np.ndarray) -> IterationUpdate:
        """
        The IterationUpdate of a change from u to u + du (both absolute): the
        maximum relative change |du / u_new| of each atom (and ne and nh_tot),
        and where it occurs, as stat_equil reports it (the flat index into the
        [Nlevel, Nspace] populations, or the depth index).
        """
        u_new = u + du
        with np.errstate(divide='ignore', invalid='ignore'):
            rel = np.where(u_new != 0.0, np.abs(du / u_new), 0.0)

        update = IterationUpdate(
            self.ctx,
            updated_pops=True,
            ng_accelerated=[False] * len(self.atoms),
        )

        for i in range(len(self.atoms)):
            block = rel[self.atom_rows(i)]
            idx = int(np.argmax(block))
            update.dpops.append(float(block.flat[idx]))
            update.dpops_max_idx.append(idx)
        if self.conserve_charge:
            idx = int(np.argmax(rel[self.ne_row]))
            update.updated_ne = True
            update.dne_max = float(rel[self.ne_row, idx])
            update.dne_max_idx = idx
        if self.conserve_pressure:
            dnh = np.abs(1.0 - self.nh_tot(u) / self.nh_tot(u_new))
            idx = int(np.argmax(dnh))
            update.updated_nh_tot = True
            update.dnh_tot_max = float(dnh[idx])
            update.dnh_tot_max_idx = idx
        return update

    def begin_step(self) -> Tuple[IterationUpdate, IterationUpdate]:
        """
        Start a step: the formal solution at the current state, then compute the
        residual, MALI population update, and setup the preconditioner.

        Returns
        -------
        J_update : IterationUpdate
            The update of the formal solution.
        pops_update : IterationUpdate
            The size of the MALI update from this formal solution.
        """
        ctx = self.ctx
        # NOTE(cmo): Every residual of the step must see the same J, i.e. that
        # used internally by the base formal solution, which then updates J.
        # That updated J is stored until the end of the step.
        J = ctx.spect.J
        self.J_lagged = np.copy(J)
        extra_params = dict(self.extra_params) if self.extra_params is not None else {}
        if self.opts.j_update == 'ali':
            extra_params['PsiBar'] = self.psi_bar

        J_update = ctx.formal_sol_gamma_matrices(extra_params=extra_params)

        if self.opts.j_update == 'ali':
            sca = np.asarray(ctx.background.sca)
            self.J_next = self.J_lagged + (J - self.J_lagged) / (1.0 - self.psi_bar * sca)
        else:
            self.J_next = np.copy(J)

        # NOTE(cmo): Reset J and setup state for step
        J[...] = self.J_lagged
        self.base = self.snapshot()
        self.u_base = self.state(self.base)
        self.scale = self.compute_scale()
        self.i_elim = {i: np.argmax(self.base['n'][i], axis=0) for i in self.se_atom_idxs}
        self.setup_preconditioner()
        self.F0 = self.residual()
        self.r0 = self.precondition(self.F0)
        pops_update = self.pops_update(-self.r0 * self.scale, self.u_base)
        return J_update, pops_update

    def mali_step(self):
        """
        Take a single, linear, MALI step instead of an inexact Newton step.
        """
        self.set_state(1.0, -self.r0)
        self.finish_step()

    def finish_step(self):
        """
        Update J to the preserved value from the base state solve (and with
        pressure conservation the line profiles).
        """
        self.ctx.spect.J[...] = self.J_next
        self.J_lagged = None
        self.J_next = None
        if self.conserve_pressure:
            refresh_profiles(self.ctx)

    def prd_redistribute(self) -> IterationUpdate:
        """
        After a step, update rho of the PRD lines with a fixed number of
        sub-iterations (no early exit), accelerated by Anderson acceleration.

        Returns
        -------
        update : IterationUpdate
            The update of the sub-iterations (their changes in rho before
            mixing).
        """
        accel = self.rho_accel
        if accel is not None:
            # NOTE(cmo): Only accelerate within fixed population region (i.e.
            # not across Newton steps)
            accel.reset()

        updates = []
        for _ in range(self.opts.prd_sub_iter):
            # NOTE(cmo): We flatten all the rhos into one contiguous vector for
            # acceleration
            rho_used = None
            if accel is not None:
                rho_used = np.concatenate(
                    [np.asarray(t.rho_prd).reshape(-1) for t in self.prd_trans]
                )
            # NOTE(cmo): The classical MALI PRD starts with a scattering integral, followed by a formal solution, as it assumes that the previous formal solution was valid for the current population state. That's not the case here, so we introduce fs_first, that runs a PRD FS, followed by the scattering integral. We also run 1 iteration n times, so we can tack our Anderson acceleration on.
            updates.append(self.ctx.prd_redistribute(max_iter=1, tol=0.0, fs_first=True))
            if accel is None:
                continue

            rho = np.concatenate([np.asarray(t.rho_prd).reshape(-1) for t in self.prd_trans])
            with np.errstate(divide='ignore', invalid='ignore'):
                change = np.abs(rho - rho_used) / np.abs(rho)

            if np.nanmax(change) > self.opts.prd_anderson_restart:
                # NOTE(cmo): Change was too large to use acceleration.
                accel.reset()
                continue

            mixed = accel(rho_used, rho)
            # NOTE(cmo): If rho goes negative anywhere in the accelerated
            # vector, replace it with the iterated value.
            mixed = np.where(mixed > 0.0, mixed, rho)
            start = 0
            for t in self.prd_trans:
                r = np.asarray(t.rho_prd)
                r[...] = mixed[start : start + r.size].reshape(r.shape)
                start += r.size

        update = updates[-1]
        update.Nprd_sub_iter = sum(u.Nprd_sub_iter for u in updates)
        update.drho = [d for u in updates for d in u.drho]
        update.drho_max_idx = [d for u in updates for d in u.drho_max_idx]
        update.dJ_prd_max = [d for u in updates for d in u.dJ_prd_max]
        update.dJ_prd_max_idx = [d for u in updates for d in u.dJ_prd_max_idx]
        return update

    def newton_step(self, log: Optional[Callable[[str], None]] = None):
        """
        Take a Newton step (or fall back to a MALI update if the linear solve fails).

        Parameters
        ----------
        log : callable, optional
            A function to log information about the step.
        """
        opts = self.opts
        b = -self.r0
        res_norm = norm(self.r0)

        eta = opts.eta_max
        # NOTE(cmo): If we have previous solves look at the contraction rate and
        # use Eisenstat-Walker's choice 2 to estimate the forcing term to
        # minimise the useful inner solver tolerance.
        if self.prev_res_norm > 0.0:
            eta = opts.ew_gamma * (res_norm / self.prev_res_norm) ** 2
            safe = opts.ew_gamma * self.prev_eta**2
            if safe > 0.1:
                eta = max(eta, safe)
            eta = min(eta, opts.eta_max)

        dx, gm = gmres(self.apply, b, eta, opts.krylov_max)
        self.num_newton += 1
        self.num_krylov += gm.iterations

        fallback = gm.rel_residual > opts.fallback_residual
        if fallback:
            # NOTE(cmo): Do a MALI step because GMRES can't reduce the residual enough
            self.num_fallback += 1
            dx = b

        n_sub = 0
        if not fallback:
            # NOTE(cmo): If the Newton step would be clamped replace the
            # solution at this location with a MALI step (ensuring positivity
            # plus a bit).
            clamped = self.u_base + dx * self.scale < opts.clamp * self.u_base
            mask = clamped.any(axis=0)
            dx = np.where(mask, b, dx)
            n_sub = int(mask.sum())
            self.num_substituted += n_sub

        self.res_norms.append(res_norm)
        self.fallbacks.append(fallback)
        u_new = self.set_state(1.0, dx, clamp=opts.clamp)
        self.finish_step()

        if log is not None:
            step_update = self.pops_update(u_new - self.u_base, self.u_base)
            log(
                f'    JFNK: ||M^-1 F|| = {res_norm:.3e}, eta = {eta:.2e}, '
                f'{gm.iterations} Krylov (rel. residual {gm.rel_residual:.2e})'
                f'{", MALI fallback" if fallback else ""}, '
                f'MALI step at {n_sub} depths, '
                f'step max change {step_update.dpops_max:.3e}'
            )
        self.prev_res_norm = res_norm
        self.prev_eta = eta
