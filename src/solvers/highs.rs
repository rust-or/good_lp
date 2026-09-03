//! A solver that uses [highs](https://docs.rs/highs), a parallel C++ solver.

use crate::solvers::{
    MipGapError, ObjectiveDirection, ResolutionError, Solution, SolutionStatus, SolutionWithDual,
    SolverModel, WithMipGap, WithTimeLimit,
};
use crate::{Constraint, IntoAffineExpression, Variable, WithInitialSolution};
use crate::{
    constraint::ConstraintReference,
    solvers::DualValues,
    variable::{UnsolvedProblem, VariableDefinition},
};
use highs::{HighsModelStatus, HighsSolutionStatus};
use std::collections::HashMap;
use std::iter::FromIterator;

/// The [highs](https://docs.rs/highs) solver,
/// to be used with [UnsolvedProblem::using].
///
/// This solver does not support integer variables and will panic
/// if given a problem with integer variables.
pub fn highs(to_solve: UnsolvedProblem) -> HighsProblem {
    let mut highs_problem = highs::RowProblem::default();
    let sense = match to_solve.direction {
        ObjectiveDirection::Maximisation => highs::Sense::Maximise,
        ObjectiveDirection::Minimisation => highs::Sense::Minimise,
    };
    let mut columns = Vec::with_capacity(to_solve.variables.len());
    let mut initial_solution = Vec::with_capacity(to_solve.variables.initial_solution_len());

    for (
        var,
        &VariableDefinition {
            min,
            max,
            initial,
            is_integer,
            ..
        },
    ) in to_solve.variables.iter_variables_with_def()
    {
        let &col_factor = to_solve
            .objective
            .linear
            .coefficients
            .get(&var)
            .unwrap_or(&0.);
        let col = highs_problem.add_column_with_integrality(col_factor, min..max, is_integer);
        columns.push(col);
        if let Some(val) = initial {
            initial_solution.push((var, val));
        }
    }
    let mut problem = HighsProblem {
        sense,
        highs_problem,
        columns,
        initial_solution: None,
        verbose: false,
        options: Default::default(),
    };
    if !initial_solution.is_empty() {
        problem = problem.with_initial_solution(initial_solution);
    }
    problem
}

/// Presolve option
#[derive(Debug, Clone, Copy)]
pub enum HighsPresolveType {
    /// off
    Off,
    /// choose
    Choose,
    /// on
    On,
}

impl HighsPresolveType {
    fn as_str(&self) -> &str {
        match self {
            HighsPresolveType::Off => "off",
            HighsPresolveType::Choose => "choose",
            HighsPresolveType::On => "on",
        }
    }
}

/// Solver option
#[derive(Debug, Clone, Copy)]
pub enum HighsSolverType {
    /// simplex
    Simplex,
    /// choose
    Choose,
    /// ipm
    Ipm,
}

impl HighsSolverType {
    fn as_str(&self) -> &str {
        match self {
            HighsSolverType::Simplex => "simplex",
            HighsSolverType::Choose => "choose",
            HighsSolverType::Ipm => "ipm",
        }
    }
}

/// Parallel option
#[derive(Debug, Clone, Copy)]
pub enum HighsParallelType {
    /// off
    Off,
    /// choose
    Choose,
    /// on
    On,
}

impl HighsParallelType {
    fn as_str(&self) -> &str {
        match self {
            HighsParallelType::Off => "off",
            HighsParallelType::Choose => "choose",
            HighsParallelType::On => "on",
        }
    }
}

/// A HiGHS option value.
#[derive(Debug, Clone)]
pub enum HighsOptionValue {
    /// String option
    String(String),
    /// Boolean option
    Bool(bool),
    /// Integer option
    Int(i32),
    /// Floating point number option
    Float(f64),
}
impl HighsOptionValue {
    /// Gets the float option if applicable.
    pub fn as_float(&self) -> Option<f64> {
        if let &Self::Float(v) = self {
            Some(v)
        } else {
            None
        }
    }
}
impl From<bool> for HighsOptionValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}
impl From<i32> for HighsOptionValue {
    fn from(v: i32) -> Self {
        Self::Int(v)
    }
}
impl From<f64> for HighsOptionValue {
    fn from(v: f64) -> Self {
        Self::Float(v)
    }
}
impl From<String> for HighsOptionValue {
    fn from(v: String) -> Self {
        Self::String(v)
    }
}
impl From<&str> for HighsOptionValue {
    fn from(v: &str) -> Self {
        Self::String(v.into())
    }
}

/// A HiGHS model
#[derive(Debug)]
pub struct HighsProblem {
    sense: highs::Sense,
    highs_problem: highs::RowProblem,
    columns: Vec<highs::Col>,
    initial_solution: Option<Vec<(Variable, f64)>>,
    verbose: bool,
    options: HashMap<String, HighsOptionValue>,
}

impl HighsProblem {
    /// Solve this model and return the status reported by HiGHS.
    ///
    /// # Warning
    ///
    /// HiGHS may report [`HighsModelStatus::UnboundedOrInfeasible`] for a mixed-integer
    /// model when it cannot distinguish between the two statuses. The generic
    /// [`SolverModel::solve`] method maps that status to [`ResolutionError::Infeasible`].
    /// Use this method when that distinction matters.
    pub fn solve_with_highs_status(self) -> Result<HighsModelStatus, ResolutionError> {
        self.solve_inner().map(|solved| solved.status())
    }

    /// Get a highs model for this problem. Panics if the problem is invalid.
    pub fn into_inner(self) -> highs::Model {
        self.try_into_inner().expect("HiGHS error: invalid problem")
    }

    /// Build a highs model for this problem.
    pub fn try_into_inner(self) -> Result<highs::Model, ResolutionError> {
        self.highs_problem
            .try_optimise(self.sense)
            .map_err(|e| ResolutionError::Str(format!("HiGHS error while building model: {e:?}")))
    }

    /// Sets whether or not HiGHS should display verbose logging information to the console
    pub fn set_verbose(&mut self, verbose: bool) {
        self.verbose = verbose
    }

    /// Sets the HiGHS option. See <https://ergo-code.github.io/HiGHS/dev/options/definitions/>
    pub fn set_option<K: Into<String>, V: Into<HighsOptionValue>>(
        mut self,
        key: K,
        value: V,
    ) -> Self {
        self.options.insert(key.into(), value.into());
        self
    }

    /// Sets HiGHS Presolve Option
    pub fn set_presolve(self, presolve: HighsPresolveType) -> HighsProblem {
        self.set_option("presolve", presolve.as_str())
    }

    /// Sets HiGHS Solver Option
    pub fn set_solver(self, solver: HighsSolverType) -> HighsProblem {
        self.set_option("solver", solver.as_str())
    }

    /// Sets HiGHS Parallel Option
    pub fn set_parallel(self, parallel: HighsParallelType) -> HighsProblem {
        self.set_option("parallel", parallel.as_str())
    }

    /// Sets HiGHS Tolerance on Absolute Gap Option
    pub fn set_mip_abs_gap(self, mip_abs_gap: f32) -> Result<HighsProblem, MipGapError> {
        if mip_abs_gap.is_sign_negative() {
            Err(MipGapError::Negative)
        } else if mip_abs_gap.is_infinite() {
            Err(MipGapError::Infinite)
        } else {
            Ok(self.set_option("mip_abs_gap", mip_abs_gap as f64))
        }
    }

    /// Sets HiGHS Tolerance on Relative Gap Option
    pub fn set_mip_rel_gap(self, mip_rel_gap: f32) -> Result<HighsProblem, MipGapError> {
        if mip_rel_gap.is_sign_negative() {
            Err(MipGapError::Negative)
        } else if mip_rel_gap.is_infinite() {
            Err(MipGapError::Infinite)
        } else {
            Ok(self.set_option("mip_rel_gap", mip_rel_gap as f64))
        }
    }

    /// Sets HiGHS Time Limit Option
    pub fn set_time_limit(self, time_limit: f64) -> HighsProblem {
        self.set_option("time_limit", time_limit)
    }

    /// Sets number of threads used by HiGHS
    pub fn set_threads(self, threads: u32) -> HighsProblem {
        self.set_option("threads", threads as i32)
    }

    fn solve_inner(mut self) -> Result<highs::SolvedModel, ResolutionError> {
        let verbose = self.verbose;
        let options = std::mem::take(&mut self.options);
        let initial_solution = self.initial_solution.as_ref().map(|pairs| {
            pairs
                .iter()
                .fold(vec![0.0; self.columns.len()], |mut sol, (var, val)| {
                    sol[var.index()] = *val;
                    sol
                })
        });

        let mut model = self.try_into_inner()?;

        if verbose {
            model.set_option(&b"output_flag"[..], true);
            model.set_option(&b"log_to_console"[..], true);
            model.set_option(&b"log_dev_level"[..], 2);
        }

        for (k, v) in options {
            let result = match v {
                HighsOptionValue::String(v) => model.try_set_option(k.as_str(), v.as_str()),
                HighsOptionValue::Float(v) => model.try_set_option(k.as_str(), v),
                HighsOptionValue::Bool(v) => model.try_set_option(k.as_str(), v),
                HighsOptionValue::Int(v) => model.try_set_option(k.as_str(), v),
            };

            result.map_err(|_| {
                ResolutionError::Str(format!("HiGHS error while setting option {k}"))
            })?;
        }

        if initial_solution.is_some() {
            model.set_solution(initial_solution.as_deref(), None, None, None);
        }

        model
            .try_solve()
            .map_err(|e| ResolutionError::Str(format!("HiGHS error while solving model: {e:?}")))
    }
}

impl SolverModel for HighsProblem {
    type Solution = HighsSolution;
    type Error = ResolutionError;

    fn solve(self) -> Result<Self::Solution, Self::Error> {
        let solved = self.solve_inner()?;

        let status = match solved.status() {
            HighsModelStatus::NotSet => return Err(ResolutionError::Other("NotSet")),
            HighsModelStatus::LoadError => return Err(ResolutionError::Other("LoadError")),
            HighsModelStatus::ModelError => return Err(ResolutionError::Other("ModelError")),
            HighsModelStatus::PresolveError => return Err(ResolutionError::Other("PresolveError")),
            HighsModelStatus::SolveError => return Err(ResolutionError::Other("SolveError")),
            HighsModelStatus::PostsolveError => {
                return Err(ResolutionError::Other("PostsolveError"));
            }
            HighsModelStatus::ModelEmpty => return Err(ResolutionError::Other("ModelEmpty")),
            HighsModelStatus::Infeasible => return Err(ResolutionError::Infeasible),
            HighsModelStatus::Unbounded => return Err(ResolutionError::Unbounded),
            HighsModelStatus::UnboundedOrInfeasible => return Err(ResolutionError::Infeasible),
            HighsModelStatus::ReachedTimeLimit
            | HighsModelStatus::ReachedSolutionLimit
            | HighsModelStatus::ReachedInterrupt
            | HighsModelStatus::ReachedIterationLimit
            | HighsModelStatus::ReachedMemoryLimit => SolutionStatus::TimeLimit,
            HighsModelStatus::Optimal
            | HighsModelStatus::ObjectiveBound
            | HighsModelStatus::ObjectiveTarget => {
                let gap = solved.mip_gap();
                if gap.is_finite() && gap > 0.0 {
                    SolutionStatus::GapLimit
                } else {
                    SolutionStatus::Optimal
                }
            }
            _ => return Err(ResolutionError::Other("Unknown")),
        };
        if solved.primal_solution_status() == HighsSolutionStatus::Feasible {
            Ok(HighsSolution {
                status,
                solution: solved.get_solution(),
            })
        } else {
            Err(ResolutionError::Other("NoSolutionFound"))
        }
    }

    fn add_constraint(&mut self, constraint: Constraint) -> ConstraintReference {
        let index = self.highs_problem.num_rows();
        let is_equality = constraint.is_equality();
        let is_greater_than_or_equal = constraint.is_greater_than_or_equal();
        let upper_bound = -constraint.expression.constant();
        let columns = &self.columns;
        let factors = constraint
            .expression
            .linear_coefficients()
            .map(|(variable, factor)| (columns[variable.index()], factor));
        if is_equality {
            self.highs_problem
                .add_row(upper_bound..=upper_bound, factors);
        } else if is_greater_than_or_equal {
            // Constraint expressions are normalized as <= rows. Reverse the
            // coefficients and bound so HiGHS receives the original >= row.
            self.highs_problem.add_row(
                -upper_bound..,
                factors.map(|(variable, factor)| (variable, -factor)),
            );
        } else {
            self.highs_problem.add_row(..=upper_bound, factors);
        }
        ConstraintReference { index }
    }

    fn name() -> &'static str {
        "Highs"
    }
}

impl WithInitialSolution for HighsProblem {
    fn with_initial_solution(
        mut self,
        solution: impl IntoIterator<Item = (Variable, f64)>,
    ) -> Self {
        self.initial_solution = Some(Vec::from_iter(solution));
        self
    }
}

impl WithTimeLimit for HighsProblem {
    fn with_time_limit<T: Into<f64>>(self, seconds: T) -> Self {
        self.set_time_limit(seconds.into())
    }
}

/// The solution to a highs problem
#[derive(Debug)]
pub struct HighsSolution {
    status: SolutionStatus,
    solution: highs::Solution,
}

impl HighsSolution {
    /// Returns the highs solution object. You can use it to fetch dual values
    pub fn into_inner(self) -> highs::Solution {
        self.solution
    }
}

impl Solution for HighsSolution {
    fn status(&self) -> SolutionStatus {
        self.status
    }
    fn value(&self, variable: Variable) -> f64 {
        self.solution.columns()[variable.index()]
    }
}

impl DualValues for &HighsSolution {
    fn dual(&self, constraint: ConstraintReference) -> f64 {
        self.solution.dual_rows()[constraint.index]
    }
}

impl<'a> SolutionWithDual<'a> for HighsSolution {
    type Dual = &'a HighsSolution;

    fn compute_dual(&'a mut self) -> &'a HighsSolution {
        self
    }
}

impl WithMipGap for HighsProblem {
    fn mip_gap(&self) -> Option<f32> {
        self.options
            .get("mip_rel_gap")?
            .as_float()
            .map(|v| v as f32)
    }

    fn with_mip_gap(self, mip_gap: f32) -> Result<Self, MipGapError> {
        self.set_mip_rel_gap(mip_gap)
    }
}

#[cfg(test)]
mod tests {
    use super::highs;
    use crate::{
        Expression, Solution, SolverModel, WithInitialSolution, WithMipGap, constraint,
        solvers::{SolutionStatus, WithTimeLimit},
        variable, variables,
    };
    use highs::HighsModelStatus;

    #[test]
    fn can_get_highs_model_status() {
        variables! { vars: 0 <= x (integer); }
        let status = vars
            .minimise(-x)
            .using(highs)
            .solve_with_highs_status()
            .unwrap();

        assert_eq!(status, HighsModelStatus::UnboundedOrInfeasible);
    }

    #[test]
    fn can_solve_with_time_limit() {
        let mut vars = variables!();
        let x = vars.add(variable().clamp(0, 2));
        let y = vars.add(variable().clamp(1, 3));
        let solution = vars
            .maximise(x + y)
            .using(highs)
            .with((2 * x + y) << 4)
            .with_time_limit(0)
            .solve()
            .unwrap();
        assert!(matches!(solution.status(), SolutionStatus::TimeLimit));
        assert_eq!((solution.value(x), solution.value(y)), (0., 1.))
    }

    #[test]
    fn can_solve_with_gap_limit() {
        let gap = 0.5;
        let (status_optimal, value_optimal) = knapsack_value(None);
        let (status_with_gap, value_with_gap) = knapsack_value(Some(gap));

        assert!(matches!(status_optimal, SolutionStatus::Optimal));
        // HiGHS can find the best solution before proving it is optimal.
        assert!(matches!(
            status_with_gap,
            SolutionStatus::GapLimit | SolutionStatus::Optimal
        ));
        let relative_gap = (value_optimal - value_with_gap) / value_with_gap.abs();
        assert!(
            (-1e-8..=f64::from(gap) + 1e-8).contains(&relative_gap),
            "objective {value_with_gap} is outside the gap limit {gap} for optimum {value_optimal}"
        );
    }

    fn knapsack_value(mipgap: Option<f32>) -> (SolutionStatus, f64) {
        // (value, cost) of each object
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

        let mut prob_vars = variables!();
        let mut objective = Expression::with_capacity(objects.len());
        let mut constraint = Expression::with_capacity(objects.len());

        let budget: f64 = 25.0;
        for (value, cost) in objects {
            let var = prob_vars.add(variable().binary());
            objective.add_mul(value, var);
            constraint.add_mul(cost, var);
        }

        let mut model = prob_vars.maximise(objective.clone()).using(highs);

        if let Some(gap) = mipgap {
            model = model.with_mip_gap(gap).unwrap();
        }

        model.add_constraint(constraint.leq(budget));

        let solution = model.solve().unwrap();

        // For this example we're interested only in the total value, not in the objects selected
        (solution.status(), objective.eval_with(&solution))
    }

    #[test]
    fn can_solve_with_inequality() {
        let mut vars = variables!();
        let x = vars.add(variable().clamp(0, 2));
        let y = vars.add(variable().clamp(1, 3));
        let solution = vars
            .maximise(x + y)
            .using(highs)
            .with((2 * x + y) << 4)
            .solve()
            .unwrap();
        assert_eq!((solution.value(x), solution.value(y)), (0.5, 3.))
    }

    #[test]
    fn can_solve_with_initial_solution() {
        // Solve problem initially
        let mut vars = variables!();
        let x = vars.add(variable().clamp(0, 2));
        let y = vars.add(variable().clamp(1, 3));
        let solution = vars
            .maximise(x + y)
            .using(highs)
            .with((2 * x + y) << 4)
            .solve()
            .unwrap();
        let initial_x = solution.value(x);
        let initial_y = solution.value(y);
        // Recreate same problem with initial values
        let mut vars = variables!();
        let x = vars.add(variable().clamp(0, 2));
        let y = vars.add(variable().clamp(1, 3));
        let solution = vars
            .maximise(x + y)
            .using(highs)
            .with((2 * x + y) << 4)
            .with_initial_solution([(x, initial_x), (y, initial_y)])
            .set_time_limit(0.0)
            .solve()
            .unwrap();

        assert_eq!((solution.value(x), solution.value(y)), (0.5, 3.));
    }

    #[test]
    fn can_solve_with_initial_variable_values() {
        // Solve problem initially
        let mut vars = variables!();
        let x = vars.add(variable().clamp(0, 2));
        let y = vars.add(variable().clamp(1, 3));
        let solution = vars
            .maximise(x + y)
            .using(highs)
            .with((2 * x + y) << 4)
            .solve()
            .unwrap();
        let initial_x = solution.value(x);
        let initial_y = solution.value(y);
        // Recreate same problem with initial values
        let mut vars = variables!();
        let x = vars.add(variable().clamp(0, 2).initial(initial_x));
        let y = vars.add(variable().clamp(1, 3).initial(initial_y));
        let solution = vars
            .maximise(x + y)
            .using(highs)
            .with((2 * x + y) << 4)
            .set_time_limit(0.0)
            .solve()
            .unwrap();

        assert_eq!((solution.value(x), solution.value(y)), (0.5, 3.));
    }

    #[test]
    fn can_solve_with_equality() {
        let mut vars = variables!();
        let x = vars.add(variable().clamp(0, 2).integer());
        let y = vars.add(variable().clamp(1, 3).integer());
        let solution = vars
            .maximise(x + y)
            .using(highs)
            .with(constraint!(2 * x + y == 4))
            .with(constraint!(x + 2 * y <= 5))
            .solve()
            .unwrap();
        assert_eq!((solution.value(x), solution.value(y)), (1., 2.));
    }
}
