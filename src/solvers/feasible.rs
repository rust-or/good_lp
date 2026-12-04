//! A solver that uses [feasible](https://docs.rs/feasible), a fast pure-Rust LP and MIP solver.

use std::time::Duration;

use crate::constraint::ConstraintReference;
use crate::solvers::{
    DualValues, MipGapError, ObjectiveDirection, ResolutionError, Solution, SolutionStatus,
    SolutionWithDual, SolverModel, WithInitialSolution, WithMipGap, WithTimeLimit,
};
use crate::variable::{UnsolvedProblem, VariableDefinition};
use crate::{Constraint, IntoAffineExpression, Variable};

/// The [feasible](https://docs.rs/feasible) solver, to be used with
/// [UnsolvedProblem::using].
///
/// `feasible` is a pure-Rust (`#![forbid(unsafe_code)]`) LP and mixed-integer
/// linear programming solver with dual values, parallel branch-and-bound, and
/// WebAssembly support.
pub fn feasible(to_solve: UnsolvedProblem) -> FeasibleProblem {
    let sense = match to_solve.direction {
        ObjectiveDirection::Maximisation => ::feasible::Sense::Maximize,
        ObjectiveDirection::Minimisation => ::feasible::Sense::Minimize,
    };
    let mut model = ::feasible::Model::new(sense);
    model.set_obj_offset(to_solve.objective.constant());

    let mut vars = Vec::with_capacity(to_solve.variables.len());
    let mut initial_solution = Vec::with_capacity(to_solve.variables.initial_solution_len());
    let mut infeasible = false;

    for (
        var,
        &VariableDefinition {
            min,
            max,
            initial,
            ref name,
            is_integer,
        },
    ) in to_solve.variables.iter_variables_with_def()
    {
        let obj = to_solve
            .objective
            .linear
            .coefficients
            .get(&var)
            .copied()
            .unwrap_or(0.0);

        let bounds = if min.is_nan()
            || max.is_nan()
            || min == f64::INFINITY
            || max == f64::NEG_INFINITY
            || min > max
        {
            infeasible = true;
            (f64::NEG_INFINITY, f64::INFINITY)
        } else {
            (min, max)
        };

        let col = if is_integer {
            model.add_int_var(bounds, obj)
        } else {
            model.add_var(bounds, obj)
        };
        if !name.is_empty() {
            model.set_var_name(col, name);
        }
        vars.push(col);
        if let Some(val) = initial {
            initial_solution.push((var, val));
        }
    }

    let mut problem = FeasibleProblem {
        model,
        vars,
        options: ::feasible::Options::default(),
        initial_solution: None,
        mip_gap: None,
        infeasible,
    };
    if !initial_solution.is_empty() {
        problem = problem.with_initial_solution(initial_solution);
    }
    problem
}

/// A [feasible](https://docs.rs/feasible) model.
#[derive(Debug, Clone)]
pub struct FeasibleProblem {
    model: ::feasible::Model,
    vars: Vec<::feasible::Var>,
    options: ::feasible::Options,
    initial_solution: Option<Vec<(Variable, f64)>>,
    mip_gap: Option<f32>,
    infeasible: bool,
}

impl FeasibleProblem {
    /// Consume the wrapper and return the underlying [`feasible::Model`].
    pub fn into_inner(self) -> ::feasible::Model {
        self.model
    }

    /// Borrow the underlying [`feasible::Model`].
    pub fn inner(&self) -> &::feasible::Model {
        &self.model
    }

    /// Borrow the solver [`feasible::Options`].
    pub fn options(&self) -> &::feasible::Options {
        &self.options
    }

    /// Mutably borrow the solver [`feasible::Options`].
    pub fn options_mut(&mut self) -> &mut ::feasible::Options {
        &mut self.options
    }

    /// Replace the solver [`feasible::Options`].
    pub fn with_options(mut self, options: ::feasible::Options) -> Self {
        self.options = options;
        self
    }

    /// Enable or disable solver progress output to stderr.
    pub fn set_verbose(&mut self, verbose: bool) {
        self.options.verbose = verbose;
    }

    /// Set the number of solver threads (`0` uses all available cores, `1` runs serially).
    pub fn set_threads(mut self, threads: usize) -> Self {
        self.options.threads = threads;
        self
    }

    /// Set the relative MIP optimality gap tolerance.
    pub fn set_mip_gap(mut self, mip_gap: f32) -> Result<Self, MipGapError> {
        if mip_gap.is_sign_negative() {
            Err(MipGapError::Negative)
        } else if mip_gap.is_infinite() {
            Err(MipGapError::Infinite)
        } else if mip_gap.is_nan() {
            Err(MipGapError::Other("MIP gap cannot be NaN".into()))
        } else {
            self.mip_gap = Some(mip_gap);
            self.options.mip_gap = f64::from(mip_gap);
            Ok(self)
        }
    }

    /// Set the solve time limit in seconds.
    pub fn set_time_limit(mut self, seconds: f64) -> Self {
        if seconds.is_finite() {
            self.options.time_limit = Some(Duration::from_secs_f64(seconds.max(0.0)));
        }
        self
    }
}

impl SolverModel for FeasibleProblem {
    type Solution = FeasibleSolution;
    type Error = ResolutionError;

    fn solve(mut self) -> Result<Self::Solution, Self::Error> {
        if self.infeasible {
            return Err(ResolutionError::Infeasible);
        }

        if self.model.has_integers()
            && let Some(pairs) = self.initial_solution.take()
        {
            let mut start = Vec::with_capacity(self.vars.len());
            for &v in &self.vars {
                let (lb, ub) = self.model.bounds(v);
                start.push(0.0f64.clamp(lb, ub));
            }
            for (var, val) in pairs {
                if let Some(slot) = start.get_mut(var.index()) {
                    *slot = val;
                }
            }
            self.options.mip_start = Some(start);
        }

        let has_integers = self.model.has_integers();
        let outcome = self
            .model
            .solve(&self.options)
            .map_err(|e| ResolutionError::Str(e.to_string()))?;

        match outcome {
            ::feasible::Outcome::Optimal(sol) => {
                let status = if has_integers && self.mip_gap.is_some() {
                    let z = sol.objective();
                    let bound = sol.stats().best_bound;
                    let rel_gap = if z.is_finite() && bound.is_finite() {
                        (z - bound).abs() / z.abs().max(bound.abs()).max(1e-10)
                    } else {
                        0.0
                    };
                    if rel_gap > 1e-6 {
                        SolutionStatus::GapLimit
                    } else {
                        SolutionStatus::Optimal
                    }
                } else {
                    SolutionStatus::Optimal
                };
                Ok(FeasibleSolution {
                    status,
                    solution: sol,
                })
            }
            ::feasible::Outcome::Infeasible => Err(ResolutionError::Infeasible),
            ::feasible::Outcome::Unbounded => Err(ResolutionError::Unbounded),
            ::feasible::Outcome::Stopped {
                best: Some(sol), ..
            } => Ok(FeasibleSolution {
                status: SolutionStatus::TimeLimit,
                solution: sol,
            }),
            ::feasible::Outcome::Stopped { best: None, .. } => {
                Err(ResolutionError::Other("NoSolutionFound"))
            }
        }
    }

    fn add_constraint(&mut self, constraint: Constraint) -> ConstraintReference {
        let index = self.model.num_constrs();
        let is_equality = constraint.is_equality();
        let is_greater_than_or_equal = constraint.is_greater_than_or_equal();
        let upper_bound = -constraint.expression.constant();
        let name = constraint.name;

        let mut expr = ::feasible::LinExpr::new();
        let sign = if is_greater_than_or_equal { -1.0 } else { 1.0 };
        for (variable, factor) in constraint.expression.linear_coefficients() {
            expr.add_term(self.vars[variable.index()], sign * factor);
        }

        let constr = if is_equality {
            self.model.add_constr(expr, upper_bound)
        } else if is_greater_than_or_equal {
            // Constraint expressions are normalized as <= rows. Reverse the
            // coefficients and bound so `feasible` receives the original >=
            // row and reports shadow prices with the expected sign.
            self.model.add_constr(expr, -upper_bound..)
        } else {
            self.model.add_constr(expr, ..=upper_bound)
        };

        if let Some(name) = name {
            self.model.set_constr_name(constr, name);
        }

        ConstraintReference { index }
    }

    fn name() -> &'static str {
        "Feasible"
    }
}

impl WithInitialSolution for FeasibleProblem {
    fn with_initial_solution(
        mut self,
        solution: impl IntoIterator<Item = (Variable, f64)>,
    ) -> Self {
        self.initial_solution = Some(solution.into_iter().collect());
        self
    }
}

impl WithTimeLimit for FeasibleProblem {
    fn with_time_limit<T: Into<f64>>(self, seconds: T) -> Self {
        self.set_time_limit(seconds.into())
    }
}

impl WithMipGap for FeasibleProblem {
    fn mip_gap(&self) -> Option<f32> {
        self.mip_gap
    }

    fn with_mip_gap(self, mip_gap: f32) -> Result<Self, MipGapError> {
        self.set_mip_gap(mip_gap)
    }
}

/// The solution to a [feasible](https://docs.rs/feasible) problem.
#[derive(Debug, Clone)]
pub struct FeasibleSolution {
    status: SolutionStatus,
    solution: ::feasible::Solution,
}

impl FeasibleSolution {
    /// Consume the wrapper and return the underlying [`feasible::Solution`].
    pub fn into_inner(self) -> ::feasible::Solution {
        self.solution
    }

    /// Borrow the underlying [`feasible::Solution`].
    pub fn inner(&self) -> &::feasible::Solution {
        &self.solution
    }
}

impl Solution for FeasibleSolution {
    fn status(&self) -> SolutionStatus {
        self.status
    }

    fn value(&self, variable: Variable) -> f64 {
        self.solution
            .value(::feasible::Var::from_index(variable.index()))
    }
}

impl DualValues for &FeasibleSolution {
    fn dual(&self, constraint: ConstraintReference) -> f64 {
        self.solution
            .dual(::feasible::Constr::from_index(constraint.index))
            .expect("dual values are only available for continuous LP solutions")
    }
}

impl<'a> SolutionWithDual<'a> for FeasibleSolution {
    type Dual = &'a FeasibleSolution;

    fn compute_dual(&'a mut self) -> &'a FeasibleSolution {
        self
    }
}

#[cfg(test)]
mod tests {
    use float_eq::assert_float_eq;

    use super::feasible;
    use crate::{
        Expression, ResolutionError, Solution, SolverModel, WithInitialSolution, WithMipGap,
        constraint,
        solvers::{DualValues, SolutionStatus, SolutionWithDual, WithTimeLimit},
        variable, variables,
    };

    #[test]
    fn can_solve_lp() {
        let mut vars = variables!();
        let x = vars.add(variable().clamp(0, 2));
        let y = vars.add(variable().clamp(1, 3));
        let solution = vars
            .maximise(x + y)
            .using(feasible)
            .with((2 * x + y) << 4)
            .solve()
            .unwrap();
        assert!(matches!(solution.status(), SolutionStatus::Optimal));
        assert_float_eq!(solution.value(x), 0.5, abs <= 1e-8);
        assert_float_eq!(solution.value(y), 3.0, abs <= 1e-8);
    }

    #[test]
    fn can_solve_mip() {
        let mut vars = variables!();
        let x = vars.add(variable().clamp(0, 2).integer());
        let y = vars.add(variable().clamp(1, 3).integer());
        let solution = vars
            .maximise(x + y)
            .using(feasible)
            .with(constraint!(2 * x + y == 4))
            .with(constraint!(x + 2 * y <= 5))
            .solve()
            .unwrap();
        assert!(matches!(solution.status(), SolutionStatus::Optimal));
        assert_float_eq!(solution.value(x), 1.0, abs <= 1e-6);
        assert_float_eq!(solution.value(y), 2.0, abs <= 1e-6);
    }

    #[test]
    fn can_detect_infeasible_and_unbounded() {
        let mut vars = variables!();
        let x = vars.add(variable().min(0));
        let res = vars
            .maximise(x)
            .using(feasible)
            .with(constraint!(x <= 1))
            .with(constraint!(x >= 2))
            .solve();
        assert_eq!(res.unwrap_err(), ResolutionError::Infeasible);

        let mut vars = variables!();
        let x = vars.add(variable().min(0));
        let res = vars.maximise(x).using(feasible).solve();
        assert_eq!(res.unwrap_err(), ResolutionError::Unbounded);
    }

    #[test]
    fn can_detect_inverted_variable_bounds() {
        let mut vars = variables!();
        let x = vars.add(variable().min(5).max(3));
        let res = vars.maximise(x).using(feasible).solve();
        assert_eq!(res.unwrap_err(), ResolutionError::Infeasible);
    }

    #[test]
    fn can_compute_duals() {
        let mut vars = variables!();
        let a = vars.add(variable().clamp(0, 1));
        let b = vars.add(variable().clamp(0, 4));
        let mut pb = vars.maximise(a + b).using(feasible);
        let c1 = pb.add_constraint(constraint!(a + 2 * b <= 5));
        let non_binding = pb.add_constraint(constraint!(a + b <= 30));
        let mut solution = pb.solve().unwrap();
        let dual = solution.compute_dual();
        assert_float_eq!(dual.dual(c1), 0.5, abs <= 1e-8);
        assert_float_eq!(dual.dual(non_binding), 0.0, abs <= 1e-8);
    }

    #[test]
    fn can_solve_with_initial_solution_and_time_limit() {
        let mut vars = variables!();
        let x = vars.add(variable().binary());
        let y = vars.add(variable().binary());
        let solution = vars
            .maximise(8 * x + 5 * y)
            .using(feasible)
            .with(constraint!(4 * x + 3 * y <= 7))
            .with_initial_solution([(x, 1.0), (y, 1.0)])
            .with_time_limit(10.0)
            .solve()
            .unwrap();
        assert!(matches!(solution.status(), SolutionStatus::Optimal));
        assert_float_eq!(solution.value(x), 1.0, abs <= 1e-6);
        assert_float_eq!(solution.value(y), 1.0, abs <= 1e-6);
    }

    #[test]
    fn can_solve_with_gap_limit() {
        let objects: Vec<(f64, f64)> = vec![
            (1.87, 6.03),
            (3.22, 8.03),
            (9.91, 5.16),
            (8.31, 1.72),
            (7.00, 6.33),
            (5.15, 8.20),
            (8.01, 4.63),
            (2.22, 1.50),
            (7.04, 6.26),
            (8.99, 9.62),
            (2.13, 4.00),
            (8.02, 8.02),
            (3.07, 1.92),
            (1.98, 9.03),
            (7.23, 9.51),
            (4.08, 3.24),
            (9.65, 5.13),
            (6.53, 3.07),
            (6.76, 3.84),
            (9.63, 8.33),
        ];

        let solve_knapsack = |gap: Option<f32>| {
            let mut prob_vars = variables!();
            let mut objective = Expression::with_capacity(objects.len());
            let mut weight = Expression::with_capacity(objects.len());
            for &(value, cost) in &objects {
                let v = prob_vars.add(variable().binary());
                objective.add_mul(value, v);
                weight.add_mul(cost, v);
            }
            let mut model = prob_vars.maximise(objective.clone()).using(feasible);
            if let Some(g) = gap {
                model = model.with_mip_gap(g).unwrap();
            }
            model.add_constraint(weight.leq(25.0));
            let sol = model.solve().unwrap();
            (sol.status(), objective.eval_with(&sol))
        };

        let (status_opt, val_opt) = solve_knapsack(None);
        let (_status_gap, val_gap) = solve_knapsack(Some(0.5));
        assert!(matches!(status_opt, SolutionStatus::Optimal));
        assert!(val_gap <= val_opt + 1e-6);
        assert!(val_gap >= val_opt * 0.5 - 1e-6);
    }
}
