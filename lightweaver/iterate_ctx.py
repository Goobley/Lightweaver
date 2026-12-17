import time
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple, Type, Union

from .deprecation import accepts_old_kwargs, deprecated_names
from .iteration_update import IterationUpdate
from .jfnk import JfnkOptions, JfnkSolver

if TYPE_CHECKING:
    from . import Context


@deprecated_names
class ConvergenceCriteria:
    """
    Abstract base class for determining convergence inside `iterate_ctx_se`. A
    derived variant of this class will be instantiated by `iterate_ctx_se`
    dependent upon its arguments. The default implementation is
    `DefaultConvergenceCriteria`.

    Parameters
    ----------
    ctx : Context
        The context being iterated.
    J_tol : float
        The value of J_tol passed to `iterate_ctx_se`.
    pops_tol : float
        The value of pops_tol passed to `iterate_ctx_se`.
    rho_tol : float or None
        The value of rho_tol passed to `iterate_ctx_se`.
    """

    def __init__(self, ctx: 'Context', J_tol: float, pops_tol: float, rho_tol: Optional[float]):
        raise NotImplementedError

    def is_converged(
        self,
        J_update: IterationUpdate,
        pops_update: IterationUpdate,
        prd_update: Optional[IterationUpdate],
    ) -> bool:
        """
        This function takes the IterationUpdate objects from
        `ctx.formal_sol_gamma_matrices` and `ctx.stat_equil` and optionally from
        `ctx.prd_redistribute` (or None).  Should return a bool indicated
        whether the Context is sufficiently converged.
        """
        raise NotImplementedError


@deprecated_names(attrs=('J_tol', 'pops_tol', 'rho_tol'))
class DefaultConvergenceCriteria(ConvergenceCriteria):
    """
    Default ConvergenceCriteria implementation. Usually sufficient for
    statistical equilibrium problems, but you may occasionally need to override
    this.

    Parameters
    ----------
    ctx : Context
        The context being iterated.
    J_tol : float
        The value of J_tol passed to `iterate_ctx_se`.
    pops_tol : float
        The value of pops_tol passed to `iterate_ctx_se`.
    rho_tol : float or None
        The value of rho_tol passed to `iterate_ctx_se`.
    """

    def __init__(self, ctx: 'Context', J_tol: float, pops_tol: float, rho_tol: Optional[float]):
        self.ctx = ctx
        self.J_tol = J_tol
        self.pops_tol = pops_tol
        self.rho_tol = rho_tol

    def is_converged(
        self,
        J_update: IterationUpdate,
        pops_update: IterationUpdate,
        prd_update: Optional[IterationUpdate],
    ) -> bool:
        """
        Returns whether the context is converged.
        """
        updates = [J_update, pops_update]
        if prd_update is not None:
            updates.append(prd_update)

        terminate = True
        for update in updates:
            terminate = terminate and (update.dJ_max < self.J_tol)
            terminate = terminate and (update.dpops_max < self.pops_tol)
            if prd_update and self.rho_tol is not None:
                terminate = terminate and (update.drho_max < self.rho_tol)
        terminate = terminate and self.ctx.crsw_done

        return terminate


@accepts_old_kwargs
def iterate_ctx_se(
    ctx: 'Context',
    Nscatter: int = 3,
    max_iter: int = 2000,
    prd: bool = False,
    J_tol: Optional[float] = None,
    pops_tol: float = 1e-3,
    rho_tol: Optional[float] = None,
    prd_iter_tol: float = 1e-2,
    max_prd_sub_iter: int = 3,
    print_interval: float = 0.2,
    quiet: bool = False,
    convergence: Optional[Type[ConvergenceCriteria]] = None,
    return_final_convergence: bool = False,
    method: str = 'mali',
    jfnk_options: Optional[JfnkOptions] = None,
    update_model: Optional[Callable[['Context', bool], None]] = None,
):
    """
    Iterate a configured Context towards statistical equilibrium solution.

    Parameters
    ----------
    ctx : Context
        The context to iterate.
    Nscatter : int, optional
        The number of lambda iterations to perform for an initial estimate of J
        (default: 3).
    max_iter : int, optional
        The maximum number of iterations (including Nscatter) to take (default:
        2000).
    prd: bool, optional
        Whether to perform PRD subiterations to estimate rho for PRD lines
        (default: False).
    J_tol: float, optional
        The maximum relative change in J from one iteration to the next
        (default: 5e-3 for the 'mali' method and ignored for the 'jfnk' method
        unless provided (other than when taking MALI steps under JFNK)).
    pops_tol: float, optional
        The maximum relative change in an atomic population from one iteration
        to the next (default: 1e-3).
    rho_tol: float, optional
        The maximum relative change in rho for a PRD line on the final
        subiteration from one iteration to the next. If None, the change in rho
        will not be considered in judging convergence (default: None).
    prd_iter_tol: float, optional
        The maximum relative change in rho for a PRD line below which PRD
        subiterations will cease for this iteration (default: 1e-2). Early
        stopping ignored by 'jfnk' method.
    max_prd_sub_iter : int, optional
        The maximum number of PRD subiterations to make, whether or not rho has
        reached the tolerance of prd_iter_tol (which isn't necessary every
        iteration). (Default: 3)
    print_interval : float, optional
        The interval between printing the update size information in seconds. A
        value of 0.0 will print every iteration (default: 0.2).
    quiet : bool, optional
        Overrides any other print arguments and iterates silently if True.
        (Default: False).
    convergence : derived ConvergenceCriteria class, optional
        The ConvergenceCriteria version to be used in determining convergence.
        Will be instantiated by this function, and the `is_converged` method
        will then be used.  (Default: DefaultConvergenceCriteria).
    return_final_convergence : bool, optional
        Whether to return the IterationUpdate objects used in the final
        convergence decision, if True, these will be returned in a list as the
        second return value. (Default: False).
    method : str, optional
        The iteration method, 'mali' or 'jfnk' (default: 'mali'). 'jfnk'
        iterates with MALI until the population change falls below
        `jfnk_options.switch_change`, then switches to Jacobian-free
        Newton-Krylov iterations preconditioned by MALI (see
        `lightweaver.jfnk`).
    jfnk_options : JfnkOptions, optional
        The options of the 'jfnk' method (default: `JfnkOptions()`).
    update_model : callable(Context, bool), optional
        Called after each full iteration that has not converged (after the
        population and PRD updates), to update the model, e.g. the height scale
        of a hydrostatic atmosphere. It receives the context and whether this
        iteration is being printed in case it wants to log (default: None).
        Mostly present for Promweaver.

    Returns
    -------
    it : int
        The number of iterations taken.
    finalIterationUpdates : List[IterationUpdate], optional
        The final IterationUpdates computed, if requested by `return_final_convergence`.
    """

    if method not in ('mali', 'jfnk'):
        raise ValueError(f"Unknown iteration method '{method}' (expected 'mali' or 'jfnk').")
    if jfnk_options is None:
        jfnk_options = JfnkOptions()
    # NOTE(cmo): Unless specified, J isn't checked during JFNK iterations, but
    # during the warmup/revert to MALI, it should still be checked as usual, to
    # avoid funny business.
    J_tol_newton = J_tol if J_tol is not None else float('inf')
    if J_tol is None:
        J_tol = 5e-3

    prevPrint = 0.0
    printNow = True
    alwaysPrint = print_interval == 0.0
    startTime = time.time()

    if convergence is None:
        convergence = DefaultConvergenceCriteria
    # NOTE: Call user-overridable hooks positionally, so subclasses written with the pre-1.0
    # parameter names keep working.
    conv = mali_conv = convergence(ctx, J_tol, pops_tol, rho_tol)

    def mali_stepper():
        return MaliIteration(ctx, max_prd_sub_iter=max_prd_sub_iter, prd_iter_tol=prd_iter_tol)

    stepper: Union[MaliIteration, JfnkIteration] = mali_stepper()
    # NOTE(cmo): Kept after reverting to MALI for the summary.
    jfnk_stepper: Optional[JfnkIteration] = None

    def final_report(converged: bool):
        final_updates = [u for u in (J_update, pops_update, dRhoUpdate) if u is not None]
        if not quiet:
            duration = time.time() - startTime
            line = '-' * 80
            if converged and printNow:
                print('Final Iteration shown above.')
            else:
                print(line)
                print(f'Final Iteration: {it}')
                print(line)
                for update in final_updates:
                    print(update.compact_representation())
            print(line)
            if converged:
                print(
                    f'Context converged to statistical equilibrium in {it}'
                    f' iterations after {duration:.2f} s.'
                )
            else:
                print(
                    f'Context FAILED to converge to statistical equilibrium after {it}'
                    f' iterations (took {duration:.2f} s).'
                )
            if jfnk_stepper is not None:
                print(jfnk_stepper.summary())
            print(line)
        if return_final_convergence:
            return it, final_updates
        return it

    it = 0
    J_update: Optional[IterationUpdate] = None
    pops_update: Optional[IterationUpdate] = None
    dRhoUpdate: Optional[IterationUpdate] = None
    for it in range(max_iter):
        J_update = stepper.formal_solution()
        if not quiet and (alwaysPrint or ((now := time.time()) >= prevPrint + print_interval)):
            printNow = True
            if not alwaysPrint:
                prevPrint = now

        if not quiet and printNow:
            print(f'-- Iteration {it}:')
            print(J_update.compact_representation())

        if it < Nscatter:
            if not quiet and printNow:
                print('    (Lambda iterating background)')
            # NOTE(cmo): reset print state
            printNow = False
            continue

        pops_update, log_lines = stepper.update_pops(verbose=not quiet and printNow)
        if not quiet and printNow:
            print(pops_update.compact_representation())
            for log_line in log_lines:
                print(log_line)

        dRhoUpdate = None
        if prd:
            dRhoUpdate = stepper.prd_redistribute()
            if not quiet and printNow and dRhoUpdate is not None:
                print(dRhoUpdate.compact_representation())

        converged = conv.is_converged(J_update, pops_update, dRhoUpdate)
        # NOTE(cmo): Ensure we're out of the lambda iteration window before
        # we're _truly_ converged.
        if converged and it > Nscatter + 1:
            return final_report(converged=True)

        if update_model is not None:
            update_model(ctx, not quiet and printNow)

        if (
            method == 'jfnk'
            and jfnk_stepper is None
            and not any(pops_update.ng_accelerated)
            and pops_update.dpops_max < jfnk_options.switch_change
        ):
            # NOTE(cmo): Move to JFNK iteration
            solver = JfnkSolver(ctx, jfnk_options, prd=prd)
            stepper = jfnk_stepper = JfnkIteration(solver, pops_tol)
            conv = convergence(ctx, J_tol_newton, pops_tol, rho_tol)
            if not quiet and printNow:
                print('    (Switching to JFNK)')
        elif stepper is jfnk_stepper and jfnk_stepper.should_revert():
            # NOTE(cmo): JFNK isn't converging well, revert to MALI.
            stepper = mali_stepper()
            conv = mali_conv
            if not quiet:
                print(f'    (Reverting to MALI: {jfnk_stepper.revert_reason})')

        # NOTE(cmo): reset print state
        printNow = False

    return final_report(converged=False)


class MaliIteration:
    """
    Wrapper around MALI in a form similar to JFNK to simplify iteration code.

    Parameters
    ----------
    ctx : Context
        The context.
    max_prd_sub_iter : int, optional
        The maximum number of PRD sub-iterations (default: 3).
    prd_iter_tol : float, optional
        The tolerance on rho in the sub-iterations (default: 1e-2).
    """

    def __init__(
        self,
        ctx: 'Context',
        max_prd_sub_iter: int = 3,
        prd_iter_tol: float = 1e-2,
    ):
        self.ctx = ctx
        self.max_prd_sub_iter = max_prd_sub_iter
        self.prd_iter_tol = prd_iter_tol

    def formal_solution(self) -> IterationUpdate:
        """
        Perform a formal solution, and return the change in J.
        """
        return self.ctx.formal_sol_gamma_matrices()

    def update_pops(self, verbose: bool = False) -> Tuple[IterationUpdate, List[str]]:
        """
        Update the populations towards statistical equilibrium, and return any
        lines to log.
        """
        return self.ctx.stat_equil(), []

    def prd_redistribute(self) -> Optional[IterationUpdate]:
        """
        Perform the PRD scattering integral.
        """
        return self.ctx.prd_redistribute(max_iter=self.max_prd_sub_iter, tol=self.prd_iter_tol)

    def summary(self) -> Optional[str]:
        """
        Anything else to report at the end of the iteration.
        """
        return None


class JfnkIteration:
    """
    Wrapper for the JFNK iteration compatible with MaliIteration.

    Parameters
    ----------
    solver : JfnkSolver
        The solver object.
    pops_tol : float
        The population convergence relative tolerance.
    """

    def __init__(self, solver: JfnkSolver, pops_tol: float):
        self.solver = solver
        self.pops_tol = pops_tol
        self.pops_update: Optional[IterationUpdate] = None
        self.revert_reason: Optional[str] = None

    def formal_solution(self) -> IterationUpdate:
        """
        Perform a formal solution, and return the change in J.
        """
        J_update, self.pops_update = self.solver.begin_step()
        return J_update

    def update_pops(self, verbose: bool = False) -> Tuple[IterationUpdate, List[str]]:
        """
        Update the populations towards statistical equilibrium, and return any
        lines to log.
        """
        lines: List[str] = []
        if self.pops_update.dpops_max < self.pops_tol:
            # NOTE(cmo): The residual indicates we have converged, so just apply the MALI step to not waste the formal solution.
            self.solver.mali_step()
        else:
            # NOTE(cmo): Do a full newton step, performing extra inner Krylov
            # steps as needed.
            self.solver.newton_step(log=lines.append if verbose else None)
        return self.pops_update, lines

    def prd_redistribute(self) -> IterationUpdate:
        """
        Perform the PRD scattering integral.
        """
        return self.solver.prd_redistribute()

    def should_revert(self) -> bool:
        """
        Decide whether the JFNK iteration fall back to MALI. Saves reason to
        `revert_reason`.

        Returns
        -------
        revert : bool
            Whether to revert to MALI.
        """
        solver = self.solver
        opts = solver.opts
        n_fallback = opts.consecutive_mali_fallbacks
        if (
            n_fallback > 0
            and len(solver.fallbacks) >= n_fallback
            and all(solver.fallbacks[-n_fallback:])
        ):
            self.revert_reason = f'{n_fallback} consecutive MALI fallbacks'
            return True

        n_stall = opts.iteration_stall_length
        res = solver.res_norms
        if n_stall > 0 and len(res) > n_stall and min(res[-n_stall:]) > 0.5 * min(res[:-n_stall]):
            self.revert_reason = f'||M^-1 F|| stalled over {n_stall} Newton steps'
            return True
        return False

    def summary(self) -> Optional[str]:
        """
        Anything else to report at the end of the iteration.
        """
        solver = self.solver
        summary = (
            f'JFNK: {solver.num_newton} Newton iterations, {solver.num_krylov} extra'
            f' formal solutions (Krylov), {solver.num_fallback} MALI fallbacks,'
            f' MALI step at {solver.num_substituted} atmospheric points.'
        )
        if self.revert_reason is not None:
            summary += f' Reverted to MALI: {self.revert_reason}.'
        return summary
