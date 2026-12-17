"""
Jacobian-free Newton-Krylov iteration (`iterate_ctx_se(method='jfnk')`):
its GMRES, the frozen-radiation formal solution it relies on, the residual
and preconditioner (which must reproduce the MALI and Newton-Raphson charge
conservation updates), the finite-difference Jacobian, and convergence on
FAL-C with and without charge conservation, with PRD, and with pressure
conservation.
"""

import io
import pickle
import re
from contextlib import redirect_stdout

import numpy as np
import pytest
from scipy.sparse.linalg import gmres as scipy_gmres

import lightweaver as lw
from lightweaver.fal import Falc82
from lightweaver.jfnk import AndersonAcceleration, JfnkOptions, JfnkSolver, gmres
from lightweaver.nr_update import nr_pressure_post_update
from lightweaver.rh_atoms import (
    Al_atom,
    C_atom,
    CaII_atom,
    Fe_atom,
    H_6_atom,
    He_9_atom,
    MgII_atom,
    N_atom,
    Na_atom,
    O_atom,
    S_atom,
    Si_atom,
)


def background_rad_set():
    """
    H and Ca II active, with the usual LTE background species (whose
    bound-free opacity keeps the UV from being scattering dominated).
    """
    rad_set = lw.RadiativeSet(
        [
            H_6_atom(),
            C_atom(),
            O_atom(),
            Si_atom(),
            Al_atom(),
            CaII_atom(),
            Fe_atom(),
            He_9_atom(),
            MgII_atom(),
            N_atom(),
            Na_atom(),
            S_atom(),
        ]
    )
    rad_set.set_active('H', 'Ca')
    return rad_set


def falc_ctx(conserve_charge=False, Nthreads=1, crsw_callback=None, conserve_pressure=None):
    """
    FAL-C with H and Ca II active and the usual LTE background species. With
    charge conservation, the populations and electron density start from the
    charge-consistent LTE solution.
    """
    atmos = Falc82()
    atmos.quadrature(3)
    rad_set = background_rad_set()
    spect = rad_set.compute_wavelength_grid()
    if conserve_charge:
        eq_pops = rad_set.iterate_lte_ne_eq_pops(atmos)
    else:
        eq_pops = rad_set.compute_eq_pops(atmos)
    return lw.Context(
        atmos,
        spect,
        eq_pops,
        Nthreads=Nthreads,
        conserve_charge=conserve_charge,
        crsw_callback=crsw_callback,
        conserve_pressure=conserve_pressure,
    )


def warm_ctx(conserve_charge=False, Nthreads=1, pops_tol=0.1):
    """
    A context part-way to convergence (MALI to `pops_tol`).
    """
    ctx = falc_ctx(conserve_charge=conserve_charge, Nthreads=Nthreads)
    lw.iterate_ctx_se(ctx, pops_tol=pops_tol, J_tol=1.0, quiet=True)
    return ctx


def iterate(ctx, **kwargs):
    """
    iterate_ctx_se, returning (iterations, extra Krylov formal solutions,
    converged).
    """
    buf = io.StringIO()
    with redirect_stdout(buf):
        it = lw.iterate_ctx_se(ctx, print_interval=1e9, **kwargs)
    out = buf.getvalue()
    m = re.search(r'(\d+) extra formal solutions', out)
    krylov = int(m.group(1)) if m else 0
    return it, krylov, 'FAILED' not in out


def gmres_problem(n=40):
    """
    A non-symmetric, diagonally dominant system with a known solution.
    """
    A = np.zeros((n, n))
    for i in range(n):
        A[i, i] = 4.0 + 0.1 * i
        if i + 1 < n:
            A[i, i + 1] = -1.3
        if i > 0:
            A[i, i - 1] = -0.7
        A[i, (i * 7 + 3) % n] += 0.2
    x_true = np.sin(0.3 * np.arange(n)) + 1.5
    return A, x_true, A @ x_true


def test_gmres_max_iter():
    A, _, b = gmres_problem()
    x, res = gmres(lambda v: A @ v, b, 1e-12, 3)
    assert res.iterations == 3
    true_rel = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
    assert true_rel == pytest.approx(res.rel_residual, rel=1e-8)
    assert res.rel_residual < 1.0


def test_gmres_matches_scipy():
    A, _, b = gmres_problem()
    x, res = gmres(lambda v: A @ v, b, 1e-12, 6)
    x_sp, _ = scipy_gmres(A, b, rtol=1e-12, restart=6, maxiter=1)
    np.testing.assert_allclose(x, x_sp, rtol=1e-8)


def test_anderson_mixing_linear():
    """
    For a linear fixed point x = A x + b in n dimensions, Anderson mixing with
    m >= n differences is exact after n + 1 evaluations.
    """
    n = 4
    rng = np.random.default_rng(3)
    A = 0.9 * rng.random((n, n)) / n
    b = rng.random(n)
    x_star = np.linalg.solve(np.eye(n) - A, b)
    mix = AndersonAcceleration(n)
    x = np.zeros(n)
    for _ in range(n + 2):
        x = mix(x, A @ x + b)
    np.testing.assert_allclose(x, x_star, rtol=1e-10)


def anderson_reference(rhos, ps, m):
    """
    Direct Anderson mixing from the last m + 1 (rho, P) pairs, recomputing
    every residual and difference.
    """
    rhos, ps = rhos[-(m + 1) :], ps[-(m + 1) :]
    if len(rhos) < 2:
        return ps[-1]
    fs = [p - r for r, p in zip(rhos, ps)]
    dF = np.stack([fs[i + 1] - fs[i] for i in range(len(fs) - 1)], axis=1)
    dP = np.stack([ps[i + 1] - ps[i] for i in range(len(ps) - 1)], axis=1)
    gamma = np.linalg.lstsq(dF, fs[-1], rcond=None)[0]
    return ps[-1] - dP @ gamma


# Formal solution at frozen radiation
@pytest.mark.parametrize('Nthreads', [1, 2])
def test_frozen_radiation_formal_solution(Nthreads):
    """
    A formal solution at frozen radiation computes only Gamma: J, I and the
    rates are untouched, CRSW is not advanced, and Gamma matches that of a
    normal formal solution from the same J.
    """
    ctx = warm_ctx(Nthreads=Nthreads)
    J = np.asarray(ctx.spect.J)
    I = np.asarray(ctx.spect.I)
    J0, I0 = np.copy(J), np.copy(I)
    rates0 = [(np.copy(t.Rij), np.copy(t.Rji)) for a in ctx.active_atoms for t in a.trans]

    update = ctx.formal_sol_gamma_matrices(frozen_radiation=True)
    assert not update.updated_J
    assert update.dJ_max == 0.0
    np.testing.assert_array_equal(J, J0)
    np.testing.assert_array_equal(I, I0)
    rates1 = [(t.Rij, t.Rji) for a in ctx.active_atoms for t in a.trans]
    for (Rij0, Rji0), (Rij1, Rji1) in zip(rates0, rates1):
        np.testing.assert_array_equal(Rij1, Rij0)
        np.testing.assert_array_equal(Rji1, Rji0)
    Gamma_frozen = [np.copy(a.Gamma) for a in ctx.active_atoms]

    # Gamma depends on J only through the source function, so it
    # matches that of a normal formal solution from the same J.
    ctx.formal_sol_gamma_matrices()
    for a, G in zip(ctx.active_atoms, Gamma_frozen):
        np.testing.assert_allclose(a.Gamma, G, rtol=1e-12, atol=0.0)

    ctx = falc_ctx(crsw_callback=lw.CrswIterator())
    ctx.formal_sol_gamma_matrices()
    crsw = ctx.crsw_callback.val
    assert crsw > 1.0
    update = ctx.formal_sol_gamma_matrices(frozen_radiation=True)
    assert ctx.crsw_callback.val == crsw
    assert update.crsw == crsw


# Residual and preconditioner


def test_preconditioned_residual_is_mali_step():
    """
    -M^-1 F is the stat_equil (MALI) update.
    """
    ctx = warm_ctx()
    solver = JfnkSolver(ctx)
    solver.begin_step()
    n_base = [np.copy(a.n) for a in ctx.active_atoms]
    ctx.stat_equil()
    for i, (a, n) in enumerate(zip(ctx.active_atoms, n_base)):
        mali = (a.n - n) / np.asarray(a.n_total)[None, :]
        r0 = solver.r0[solver.atom_rows(i)]
        np.testing.assert_allclose(-r0, mali, rtol=0.0, atol=1e-8 * np.abs(mali).max())


@pytest.mark.parametrize('nr_h_only', [False, True])
def test_preconditioned_residual_is_nr_step(nr_h_only):
    """
    With charge conservation, -M^-1 F is the Newton-Raphson charge
    conservation update (populations and ne together) from the same state.
    With `nr_h_only`, the other atoms keep their stat_equil preconditioner.
    """
    ctx = warm_ctx(conserve_charge=True)
    ctx.nr_h_only = nr_h_only
    solver = JfnkSolver(ctx)
    solver.begin_step()
    step = -solver.r0 * solver.scale
    nr_atoms = [ctx.active_atoms[i] for i in solver.nr_atom_idxs]
    n_base = [np.copy(a.n) for a in nr_atoms]
    ne_base = np.copy(ctx.atmos.ne)
    ctx.nr_post_update(ng_update=False, h_only=ctx.nr_h_only)
    for i, a, n in zip(solver.nr_atom_idxs, nr_atoms, n_base):
        expected = a.n - n
        np.testing.assert_allclose(
            step[solver.atom_rows(i)], expected, rtol=0.0, atol=1e-8 * np.abs(expected).max()
        )
    expected = ctx.atmos.ne - ne_base
    np.testing.assert_allclose(step[-1], expected, rtol=0.0, atol=1e-8 * np.abs(expected).max())


def test_finite_difference_jacobian():
    """
    The residual is reproducible at frozen J, and the finite-difference
    Jacobian has converged with the step (first-order truncation above the
    default step, round-off well below it).
    """
    # The most demanding case: charge conservation, with the threaded
    # (not bit-reproducible) accumulation of Gamma.
    ctx = warm_ctx(conserve_charge=True, Nthreads=2, pops_tol=3e-2)
    solver = JfnkSolver(ctx)
    solver.begin_step()

    # The residual again at the base state (frozen J). Because of Nthreads=2,
    # this may not be bit identical, so give it some tolerance (had a CI issue).
    F = solver.evaluate(0.0, np.zeros_like(solver.r0))
    assert np.linalg.norm(F - solver.F0) / np.linalg.norm(solver.F0) < 1e-8

    # M^-1 J v along the MALI update for several steps, relative
    # to that at the default step.
    v = -solver.r0 / np.linalg.norm(solver.r0)
    ref = solver.apply(v)
    fd = {
        h: np.linalg.norm(solver.apply(v, h) - ref) / np.linalg.norm(ref)
        for h in (1e-2, 1e-3, 1e-5)
    }
    assert fd[1e-2] < 0.1
    assert fd[1e-3] < 1e-2
    assert fd[1e-5] < 1e-2
    # First order: the error falls with the step.
    assert fd[1e-3] < 0.3 * fd[1e-2]


# Convergence


@pytest.fixture(scope='module')
def mali_reference():
    """
    Tightly converged MALI solutions, without and with charge conservation.
    """
    refs = {}
    for cc in (False, True):
        ctx = falc_ctx(conserve_charge=cc)
        it, _, converged = iterate(ctx, pops_tol=1e-8, J_tol=1.0, max_iter=1000)
        assert converged
        refs[cc] = ([np.copy(a.n) for a in ctx.active_atoms], np.copy(ctx.atmos.ne))
    return refs


@pytest.mark.parametrize('conserve_charge', [False, True])
def test_jfnk_converges(conserve_charge, mali_reference):
    pops_tol = 1e-5
    ctx = falc_ctx(conserve_charge=conserve_charge)
    it, krylov, converged = iterate(ctx, pops_tol=pops_tol, method='jfnk', max_iter=500)
    assert converged
    mali_ctx = falc_ctx(conserve_charge=conserve_charge)
    mali_it, _, mali_converged = iterate(mali_ctx, pops_tol=pops_tol, J_tol=1.0, max_iter=500)
    assert mali_converged
    # Fewer formal solutions in total (MALI: ~140-165, JFNK: ~75-85).
    assert it + krylov < 0.75 * mali_it

    n_ref, ne_ref = mali_reference[conserve_charge]
    for a, n in zip(ctx.active_atoms, n_ref):
        np.testing.assert_allclose(a.n, n, rtol=1e-4)
    np.testing.assert_allclose(ctx.atmos.ne, ne_ref, rtol=1e-4)
    for a in ctx.active_atoms:
        np.testing.assert_allclose(a.n.sum(axis=0), a.n_total, rtol=1e-8)


def test_jfnk_warm_up_uses_mali_j_tol():
    """
    Before switching to Newton iterations, 'jfnk' is MALI, with the same J_tol
    default: if it never switches, it stops at the same iteration as MALI.
    At this loose pops_tol, J sets the stopping point (16 iterations without
    the J_tol check, 87 with it).
    """
    kwargs = dict(pops_tol=1e-1, max_iter=500)
    mali_it, _, mali_converged = iterate(falc_ctx(), **kwargs)
    opts = JfnkOptions(switch_change=0.0)
    it, krylov, converged = iterate(falc_ctx(), method='jfnk', jfnk_options=opts, **kwargs)
    assert mali_converged and converged
    assert it == mali_it and krylov == 0


def test_jfnk_revert_to_mali(mali_reference):
    """
    With every linear solve falling back, the iteration reverts to MALI
    after `consecutive_mali_fallbacks` steps and still converges.
    """
    ctx = falc_ctx()
    opts = JfnkOptions(fallback_residual=-1.0, consecutive_mali_fallbacks=3)
    buf = io.StringIO()
    with redirect_stdout(buf):
        lw.iterate_ctx_se(
            ctx, pops_tol=1e-5, J_tol=1.0, method='jfnk', jfnk_options=opts, max_iter=500
        )
    out = buf.getvalue()
    assert 'FAILED' not in out
    assert 'Reverting to MALI: 3 consecutive MALI fallbacks' in out
    assert '3 Newton iterations' in out and '3 MALI fallbacks' in out
    n_ref, _ = mali_reference[False]
    for a, n in zip(ctx.active_atoms, n_ref):
        np.testing.assert_allclose(a.n, n, rtol=1e-4)


def test_jfnk_prd():
    """
    PRD with lagged rho (redistributed after each Newton iteration): with H, Ca
    II and Mg II active, JFNK stops with rho converged (rho_tol) and closer to
    the converged populations than MALI, in fewer formal solutions.
    """

    def ctx_prd():
        atmos = Falc82()
        atmos.quadrature(3)
        rad_set = background_rad_set()
        rad_set.set_active('H', 'Ca', 'Mg')
        spect = rad_set.compute_wavelength_grid()
        eq_pops = rad_set.compute_eq_pops(atmos)
        return lw.Context(atmos, spect, eq_pops, Nthreads=2)

    kwargs = dict(prd=True, pops_tol=1e-3, rho_tol=1e-2, J_tol=1.0, max_iter=300)
    ctx = ctx_prd()
    it, krylov, converged = iterate(ctx, method='jfnk', **kwargs)
    assert converged
    mali_ctx = ctx_prd()
    mali_it, _, mali_converged = iterate(mali_ctx, **kwargs)
    assert mali_converged
    # MALI: ~110 formal solutions, JFNK: ~75.
    assert it + krylov < 0.85 * mali_it
    # MALI stops ~1e-2 from the converged populations here, JFNK
    # within ~2e-3.
    for a, b in zip(ctx.active_atoms, mali_ctx.active_atoms):
        np.testing.assert_allclose(a.n, b.n, rtol=3e-2)
    for a in ctx.active_atoms:
        np.testing.assert_allclose(a.n.sum(axis=0), a.n_total, rtol=1e-8)


def total_pressure(ctx):
    """
    The gas pressure (A nh_tot + ne) k T held by pressure conservation.
    """
    A = ctx.eq_pops.abundance.total_abundance
    atmos = ctx.atmos
    return (
        (A * np.asarray(atmos.nh_tot) + np.asarray(atmos.ne))
        * lw.KBoltzmann
        * np.asarray(atmos.temperature)
    )


def test_conserve_pressure():
    """
    Pressure conservation (with charge conservation): MALI corrects nh_tot
    after each update, JFNK solves for it with the populations and ne. Both
    hold the initial pressure and agree; JFNK takes fewer formal solutions.
    """
    pops_tol = 1e-5
    results = {}
    for method in ('mali', 'jfnk'):
        ctx = falc_ctx(conserve_charge=True, conserve_pressure=True)
        assert ctx.conserve_pressure
        p0 = total_pressure(ctx)
        nh0 = np.copy(ctx.atmos.nh_tot)
        it, krylov, converged = iterate(
            ctx, method=method, pops_tol=pops_tol, J_tol=1.0, max_iter=500
        )
        assert converged
        np.testing.assert_allclose(total_pressure(ctx), p0, rtol=1e-4)
        # nh_tot does change (the ionisation changes from LTE).
        assert np.max(np.abs(ctx.atmos.nh_tot / nh0 - 1.0)) > 1e-3
        for a in ctx.active_atoms:
            np.testing.assert_allclose(a.n.sum(axis=0), a.n_total, rtol=1e-8)
            np.testing.assert_allclose(
                a.n_total,
                ctx.eq_pops.abundance[a.element] * ctx.atmos.nh_tot,
                rtol=1e-10,
            )
        results[method] = (ctx, it + krylov)
    (jfnk, jfnk_fs), (mali, mali_fs) = results['jfnk'], results['mali']
    assert jfnk_fs < 0.75 * mali_fs
    for a, b in zip(jfnk.active_atoms, mali.active_atoms):
        np.testing.assert_allclose(a.n, b.n, rtol=3e-4)
    np.testing.assert_allclose(jfnk.atmos.ne, mali.atmos.ne, rtol=3e-4)
    np.testing.assert_allclose(jfnk.atmos.nh_tot, mali.atmos.nh_tot, rtol=3e-4)


def test_preconditioned_residual_is_pressure_step():
    """
    With charge and pressure conservation, -M^-1 F is the charge and pressure
    conservation update of the 'mali' method (from the same state).
    """
    ctx = warm_ctx(conserve_charge=True)
    ctx.set_pressure_target(0.98 * total_pressure(ctx))
    solver = JfnkSolver(ctx)
    solver.begin_step()
    step = -solver.r0 * solver.scale
    nr_atoms = [ctx.active_atoms[i] for i in solver.nr_atom_idxs]
    n_base = [np.copy(a.n) for a in nr_atoms]
    ne_base = np.copy(ctx.atmos.ne)
    nh_base = np.copy(ctx.atmos.nh_tot)
    update = nr_pressure_post_update(ctx, h_only=ctx.nr_h_only, ng_update=False)
    assert update.updated_ne and update.updated_nh_tot
    np.testing.assert_allclose(
        update.dnh_tot_max, np.max(np.abs(1.0 - nh_base / ctx.atmos.nh_tot)), rtol=1e-12
    )
    for i, a, n in zip(solver.nr_atom_idxs, nr_atoms, n_base):
        expected = a.n - n
        np.testing.assert_allclose(
            step[solver.atom_rows(i)], expected, rtol=0.0, atol=1e-8 * np.abs(expected).max()
        )
    # nh_tot is inferred from the H populations.
    for change, now, base in (
        (step[solver.ne_row], ctx.atmos.ne, ne_base),
        (step[solver.atom_rows(0)].sum(axis=0), ctx.atmos.nh_tot, nh_base),
    ):
        expected = np.asarray(now) - base
        np.testing.assert_allclose(change, expected, rtol=0.0, atol=1e-8 * np.abs(expected).max())


def test_pressure_needs_consistent_totals():
    """
    With pressure conservation, the H populations define nh_tot, so changing
    nh_tot without updating the total populations of the species is an error.
    Scaling them all by the same factor is fine.
    """
    ctx = warm_ctx(conserve_charge=True)
    ctx.set_pressure_target(total_pressure(ctx))
    nh_base = np.copy(ctx.atmos.nh_tot)
    ctx.atmos.nh_tot[:] *= 1.01
    with pytest.raises(ValueError, match='without scaling n_total'):
        nr_pressure_post_update(ctx, ng_update=False)

    ratio = ctx.atmos.nh_tot / nh_base
    for atom in ctx.eq_pops.atomic_pops:
        atom.n_total[...] *= ratio
    for atom in ctx.active_atoms:
        atom.n[...] *= ratio
    nr_pressure_post_update(ctx, ng_update=False)


def test_conserve_pressure_target():
    """
    An explicit target pressure is held, and the change in nh_tot is
    reported. A scalar target is broadcast. The target survives pickling and
    reconstruction from the state dict.
    """
    target = 0.95 * total_pressure(falc_ctx(conserve_charge=True))
    ctx = falc_ctx(conserve_charge=True, conserve_pressure=target)
    it, (J_update, pops_update) = lw.iterate_ctx_se(
        ctx,
        pops_tol=1e-4,
        method='jfnk',
        quiet=True,
        return_final_convergence=True,
        max_iter=500,
    )
    np.testing.assert_allclose(total_pressure(ctx), target, rtol=1e-3)
    assert pops_update.updated_nh_tot
    assert pops_update.dpops_max >= pops_update.dnh_tot_max
    assert 'nh_tot delta' in pops_update.compact_representation()

    restored = pickle.loads(pickle.dumps(ctx))
    np.testing.assert_array_equal(restored.pressure_target, ctx.pressure_target)
    rebuilt = lw.Context.construct_from_state_dict_with(ctx.state_dict())
    np.testing.assert_array_equal(rebuilt.pressure_target, ctx.pressure_target)
    no_cc = lw.Context.construct_from_state_dict_with(ctx.state_dict(), conserve_charge=False)
    assert not no_cc.conserve_pressure

    ctx.set_pressure_target(2.0)
    np.testing.assert_allclose(
        ctx.pressure_target, 2.0 / (lw.KBoltzmann * np.asarray(ctx.atmos.temperature)), rtol=1e-12
    )
    ctx.set_pressure_target(None)
    assert not ctx.conserve_pressure


@pytest.mark.parametrize('method', ['mali', 'jfnk'])
def test_update_model_hook(method):
    """
    `update_model` is called with the context after each iteration that has
    not converged (past the initial Lambda iterations).
    """
    ctx = falc_ctx()
    calls = []
    it = lw.iterate_ctx_se(
        ctx,
        method=method,
        pops_tol=1e-3,
        quiet=True,
        update_model=lambda c, print_now: calls.append((c, print_now)),
    )
    assert len(calls) == it - 3
    assert all(c is ctx and not print_now for c, print_now in calls)


def test_jfnk_errors():
    ctx = falc_ctx()
    with pytest.raises(ValueError, match='method'):
        lw.iterate_ctx_se(ctx, method='newton', quiet=True)
    with pytest.raises(ValueError, match='j_update'):
        JfnkOptions(j_update='exact')
    with pytest.raises(ValueError, match='prd_anderson'):
        JfnkOptions(prd_anderson=-1)
    with pytest.raises(ValueError, match='prd_sub_iter'):
        JfnkOptions(prd_sub_iter=1)
    with pytest.raises(ValueError, match='conserve_charge'):
        falc_ctx(conserve_pressure=True)
    with pytest.raises(ValueError, match='shape'):
        falc_ctx(conserve_charge=True, conserve_pressure=np.ones(3))
    ctx = falc_ctx()
    with pytest.raises(ValueError, match='conserve_charge'):
        ctx.set_pressure_target(True)
    ctx.pressure_target = np.ones(82)
    with pytest.raises(ValueError, match='conserve_charge'):
        ctx.stat_equil()
    with pytest.raises(ValueError, match='charge conservation'):
        JfnkSolver(ctx)
