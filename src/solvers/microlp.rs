//! A solver that uses [microlp](https://docs.rs/microlp), a pure rust solver.

use std::time::Duration;

use microlp::{Error, SolveOptions, TerminationReason};

use crate::affine_expression_trait::IntoAffineExpression;
use crate::solvers::MipGapError;
use crate::variable::{UnsolvedProblem, VariableDefinition};
use crate::{Constraint, Variable, WithInitialSolution, WithMipGap};
use crate::{
    constraint::ConstraintReference,
    solvers::{
        DualValues, ModelWithSOS1, ModelWithSOS2, ObjectiveDirection, ResolutionError, Solution,
        SolutionStatus, SolutionWithDual, SolverModel, WithTimeLimit,
    },
};

/// The [microlp](https://docs.rs/microlp) solver,
/// to be used with [UnsolvedProblem::using].
pub fn microlp(to_solve: UnsolvedProblem) -> MicroLpProblem {
    let UnsolvedProblem {
        objective,
        direction,
        variables,
    } = to_solve;
    let mut problem = microlp::Problem::new(match direction {
        ObjectiveDirection::Maximisation => microlp::OptimizationDirection::Maximize,
        ObjectiveDirection::Minimisation => microlp::OptimizationDirection::Minimize,
    });
    let mut initial_solution = Vec::with_capacity(variables.initial_solution_len());
    let variables: Vec<microlp::Variable> = variables
        .iter_variables_with_def()
        .map(
            |(
                var,
                &VariableDefinition {
                    min,
                    max,
                    initial,
                    is_integer,
                    ..
                },
            )| {
                let coeff = *objective.linear.coefficients.get(&var).unwrap_or(&0.);
                let microlp_var = if is_integer {
                    // microlp tightens fractional bounds inward to integers
                    // and reports a range with no integer as infeasible when
                    // the problem is solved, not when the variable is added.
                    problem.add_integer_var(coeff, (min, max))
                } else {
                    problem.add_var(coeff, (min, max))
                };
                if let Some(value) = initial {
                    initial_solution.push((microlp_var, value));
                }
                microlp_var
            },
        )
        .collect();
    MicroLpProblem {
        problem,
        variables,
        constraints: Vec::new(),
        mip_gap: None,
        time_limit: None,
        presolve: true,
        initial_solution: (!initial_solution.is_empty()).then_some(initial_solution),
    }
}

/// A microlp model
pub struct MicroLpProblem {
    problem: microlp::Problem,
    variables: Vec<microlp::Variable>,
    constraints: Vec<ConstraintDual>,
    mip_gap: Option<f32>,
    time_limit: Option<f64>,
    presolve: bool,
    initial_solution: Option<Vec<(microlp::Variable, f64)>>,
}

/// The microlp handle and scale factor for one constraint's shadow price.
#[derive(Clone, Copy)]
struct ConstraintDual {
    /// Constraint handle returned by microlp.
    constraint: microlp::Constraint,
    /// Multiplier converting microlp's dual value to good_lp's shadow price
    /// (`-1.` for `>=`, `1.` for `<=` and `==`).
    scale: f64,
}

impl MicroLpProblem {
    /// Get the inner microlp model
    pub fn as_inner(&self) -> &microlp::Problem {
        &self.problem
    }

    /// Sets whether microlp presolves the problem before solving it (on by default).
    /// Presolve tightens the bounds of integer variables and drops redundant constraints,
    /// which usually speeds up the search. It also fixes integer variables that the objective
    /// gives no reason to move, so when several solutions are optimal, turning it off can
    /// change which one is returned.
    pub fn set_presolve(mut self, presolve: bool) -> MicroLpProblem {
        self.presolve = presolve;
        self
    }

    /// Converts variables and weights into the `microlp::LinearExpr` expected
    /// by microlp's `add_sos1_constraint` and `add_sos2_constraint`.
    fn sos_members<I: IntoAffineExpression>(
        &self,
        variables_and_weights: I,
    ) -> microlp::LinearExpr {
        let mut members = microlp::LinearExpr::empty();
        for (var, weight) in variables_and_weights.linear_coefficients() {
            members.add(self.variables[var.index()], weight);
        }
        members
    }
}

impl WithTimeLimit for MicroLpProblem {
    fn with_time_limit<T: Into<f64>>(mut self, seconds: T) -> Self {
        self.time_limit = Some(seconds.into());
        self
    }
}

impl SolverModel for MicroLpProblem {
    type Solution = MicroLpSolution;
    type Error = ResolutionError;

    fn solve(self) -> Result<Self::Solution, Self::Error> {
        let mut opts = SolveOptions::default();
        opts.mip_gap = self.mip_gap.unwrap_or(0.0) as f64;
        opts.time_limit = self.time_limit.map(Duration::from_secs_f64);
        opts.presolve = self.presolve;
        opts.warm_start = self.initial_solution;
        // An interrupted outcome carries no variable values, so the time limit
        // expired before microlp found any feasible solution.
        let solution = self
            .problem
            .solve_with(opts)?
            .into_solution()
            .map_err(|_| {
                ResolutionError::Other("Time limit reached before finding a feasible solution")
            })?;
        Ok(MicroLpSolution {
            solution,
            variables: self.variables,
            constraints: self.constraints,
        })
    }

    fn add_constraint(&mut self, constraint: Constraint) -> ConstraintReference {
        let index = self.constraints.len();
        let op = if constraint.is_equality() {
            microlp::ComparisonOp::Eq
        } else {
            microlp::ComparisonOp::Le
        };
        // good_lp stores `lhs >= rhs` as `rhs - lhs <= 0` and gives microlp
        // that `<=` form. microlp's dual is the objective change per unit
        // increase of microlp's right-hand side; good_lp's shadow price is
        // per unit increase of `rhs`. Increasing `rhs` by 1 decreases
        // microlp's right-hand side by 1, so `>=` constraints use `-1.`.
        let scale = if constraint.is_greater_than_or_equal() {
            -1.
        } else {
            1.
        };
        let constant = -constraint.expression.constant;
        let mut linear_expr = microlp::LinearExpr::empty();
        for (var, coefficient) in constraint.expression.linear.coefficients {
            linear_expr.add(self.variables[var.index()], coefficient);
        }
        let constraint = self.problem.add_constraint(linear_expr, op, constant);
        self.constraints.push(ConstraintDual { constraint, scale });
        ConstraintReference { index }
    }

    fn name() -> &'static str {
        "Microlp"
    }
}

impl WithInitialSolution for MicroLpProblem {
    fn with_initial_solution(
        mut self,
        solution: impl IntoIterator<Item = (Variable, f64)>,
    ) -> Self {
        self.initial_solution = Some(
            solution
                .into_iter()
                .map(|(variable, value)| (self.variables[variable.index()], value))
                .collect(),
        );
        self
    }
}

/// microlp enforces SOS type 1 constraints during the solve, the same way it
/// enforces integer variables.
///
/// Every variable in the constraint must have finite lower and upper bounds.
/// Otherwise, [`SolverModel::solve`] returns an error. A variable in the
/// constraint that is zero in the solution is reported as microlp computed
/// it, so its value can be something like `1e-9` instead of exactly `0`.
impl ModelWithSOS1 for MicroLpProblem {
    fn add_sos1<I: IntoAffineExpression>(&mut self, variables_and_weights: I) {
        let members = self.sos_members(variables_and_weights);
        self.problem.add_sos1_constraint(members);
    }
}

/// microlp enforces SOS type 2 constraints during the solve, the same way it
/// enforces integer variables.
///
/// Every variable in the constraint must have finite lower and upper bounds,
/// and all weights must be distinct because they order the variables.
/// Otherwise, [`SolverModel::solve`] returns an error. A variable in the
/// constraint that is zero in the solution is reported as microlp computed
/// it, so its value can be something like `1e-9` instead of exactly `0`.
impl ModelWithSOS2 for MicroLpProblem {
    fn add_sos2<I: IntoAffineExpression>(&mut self, variables_and_weights: I) {
        let members = self.sos_members(variables_and_weights);
        self.problem.add_sos2_constraint(members);
    }
}

impl From<microlp::Error> for ResolutionError {
    fn from(microlp_error: Error) -> Self {
        match microlp_error {
            microlp::Error::Unbounded => Self::Unbounded,
            microlp::Error::Infeasible => Self::Infeasible,
            microlp::Error::InvalidOperation(s) => Self::Str(s),
            microlp::Error::InvalidOptions(s) => Self::Str(s),
            microlp::Error::InternalError(s) => Self::Str(s),
            // `microlp::Error` is non-exhaustive, keep the message of any new variant
            other => Self::Str(other.to_string()),
        }
    }
}

/// The solution to a microlp problem
pub struct MicroLpSolution {
    solution: microlp::Solution,
    variables: Vec<microlp::Variable>,
    constraints: Vec<ConstraintDual>,
}

impl MicroLpSolution {
    /// Returns the MicroLP solution object. You can use it to dynamically add new constraints
    pub fn into_inner(self) -> microlp::Solution {
        self.solution
    }
}

impl Solution for MicroLpSolution {
    fn status(&self) -> SolutionStatus {
        match self.solution.termination_reason() {
            // The optimality proof completed.
            TerminationReason::ProvenOptimal => SolutionStatus::Optimal,
            // A feasible incumbent was within the requested relative gap.
            TerminationReason::MipGap => SolutionStatus::GapLimit,
            // The time budget ran out with a feasible incumbent.
            TerminationReason::TimeLimit => SolutionStatus::TimeLimit,
            // The branch & bound node budget ran out with a feasible
            // incumbent, this is unused in good_lp
            TerminationReason::NodeLimit => SolutionStatus::TimeLimit,
            _ => SolutionStatus::TimeLimit,
        }
    }
    fn value(&self, variable: Variable) -> f64 {
        self.solution.var_value(self.variables[variable.index()])
    }
}

/// microlp has dual values for a problem without integer variables and
/// without special ordered sets. For any other problem, [`DualValues::dual`]
/// returns `NaN`.
impl<'a> SolutionWithDual<'a> for MicroLpSolution {
    type Dual = &'a MicroLpSolution;

    fn compute_dual(&'a mut self) -> &'a MicroLpSolution {
        self
    }
}

impl DualValues for &MicroLpSolution {
    fn dual(&self, constraint: ConstraintReference) -> f64 {
        let ConstraintDual { constraint, scale } = self.constraints[constraint.index];
        self.solution
            .dual(constraint)
            .map_or(f64::NAN, |dual| dual * scale)
    }
}

impl WithMipGap for MicroLpProblem {
    fn mip_gap(&self) -> Option<f32> {
        self.mip_gap
    }

    fn with_mip_gap(mut self, mip_gap: f32) -> Result<Self, MipGapError> {
        if mip_gap.is_sign_negative() {
            return Err(MipGapError::Negative);
        } else if mip_gap.is_infinite() {
            return Err(MipGapError::Infinite);
        }

        self.mip_gap = Option::Some(mip_gap);
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        Expression, ResolutionError, Solution, SolverModel,
        solvers::{
            DualValues, ModelWithSOS1, ModelWithSOS2, SolutionStatus, SolutionWithDual,
            WithInitialSolution, WithMipGap, WithTimeLimit,
        },
        variable, variables,
    };
    use float_eq::assert_float_eq;

    use super::microlp;

    #[test]
    fn can_solve_easy() {
        let mut vars = variables!();
        let x = vars.add(variable().clamp(0, 2));
        let y = vars.add(variable().clamp(1, 3));
        let solution = vars
            .maximise(x + y)
            .using(microlp)
            .with((2 * x + y) << 4)
            .solve()
            .unwrap();
        assert_eq!((solution.value(x), solution.value(y)), (0.5, 3.))
    }

    #[test]
    fn can_solve_milp() {
        let mut vars = variables!();

        let x = vars.add(variable().clamp(2, f64::INFINITY));
        let y = vars.add(variable().clamp(0, 7));
        let z = vars.add(variable().integer().clamp(0, f64::INFINITY));

        let solution = vars
            .maximise(50 * x + 40 * y + 45 * z)
            .using(microlp)
            .with((3 * x + 2 * y + z) << 20)
            .with((2 * x + y + 3 * z) << 15)
            .solve()
            .unwrap();
        assert_eq!(
            (solution.value(x), solution.value(y), solution.value(z)),
            (2.0, 6.5, 1.0)
        )
    }

    #[test]
    fn preserves_integer_points_inside_fractional_bounds() {
        let mut vars = variables!();
        let x = vars.add(variable().integer().clamp(0.9, 2.1));

        let solution = vars.minimise(x).using(microlp).solve().unwrap();

        assert_eq!(solution.value(x), 1.0);
    }

    #[test]
    fn rejects_integer_bounds_without_an_integer_point() {
        let mut vars = variables!();
        let x = vars.add(variable().integer().clamp(0.1, 0.9));

        assert!(matches!(
            vars.minimise(x).using(microlp).solve(),
            Err(ResolutionError::Infeasible)
        ));
    }

    #[test]
    fn accepts_integer_bounds_outside_the_i32_range() {
        let mut vars = variables!();
        let x = vars.add(
            variable()
                .integer()
                .clamp(i32::MAX as f64 + 1.0, i32::MAX as f64 + 2.0),
        );

        let solution = vars.minimise(x).using(microlp).solve().unwrap();

        assert_eq!(solution.value(x), i32::MAX as f64 + 1.0);
    }

    #[test]
    fn an_integer_variable_without_an_upper_bound_can_be_unbounded() {
        let mut vars = variables!();
        let x = vars.add(variable().integer().min(0));

        assert!(matches!(
            vars.maximise(x).using(microlp).solve(),
            Err(ResolutionError::Unbounded)
        ));
    }

    #[test]
    fn can_solve_with_sos1() {
        let mut vars = variables!();
        let x = vars.add(variable().clamp(0, 2));
        let y = vars.add(variable().clamp(0, 3));
        let z = vars.add(variable().integer().clamp(0, 2));
        // Without SOS1, every variable would be at its upper bound.
        let solution = vars
            .maximise(x + y + z)
            .using(microlp)
            .with_sos1(x + 2 * y + 3 * z)
            .solve()
            .unwrap();

        assert!(matches!(solution.status(), SolutionStatus::Optimal));
        assert_float_eq!(solution.value(x), 0., abs <= 1e-7);
        assert_float_eq!(solution.value(y), 3., abs <= 1e-7);
        assert_float_eq!(solution.value(z), 0., abs <= 1e-7);
    }

    #[test]
    fn can_solve_with_sos2() {
        // Piecewise-linear cost through (0, 0), (1, 3), (2, 1), and (3, 4),
        // with one variable per point. At x = 1.5 the cost is 2, halfway
        // between (1, 3) and (2, 1); without the SOS2 constraint, the solver
        // would mix (0, 0) and (2, 1) for a cost of 0.75.
        let costs = [0., 3., 1., 4.];
        let mut vars = variables!();
        let points = vars.add_vector(variable().clamp(0, 1), costs.len());
        let weighted = |weights: [f64; 4]| -> Expression {
            points.iter().zip(weights).map(|(&p, w)| w * p).sum()
        };
        let cost = weighted(costs);
        let mut model = vars.minimise(cost.clone()).using(microlp);
        model.add_constraint(weighted([1.; 4]).eq(1));
        model.add_constraint(weighted([0., 1., 2., 3.]).eq(1.5));
        // Add the points out of order on purpose: the SOS2 order comes from
        // the weights, not the order in which the variables are given.
        model.add_sos2(points[2] * 3 + points[0] + points[3] * 4 + points[1] * 2);

        let solution = model.solve().unwrap();

        assert_float_eq!(solution.eval(&cost), 2., abs <= 1e-6);
        assert_float_eq!(solution.value(points[0]), 0., abs <= 1e-7);
        assert_float_eq!(solution.value(points[1]), 0.5, abs <= 1e-6);
        assert_float_eq!(solution.value(points[2]), 0.5, abs <= 1e-6);
        assert_float_eq!(solution.value(points[3]), 0., abs <= 1e-7);
    }

    #[test]
    fn rejects_a_set_whose_variable_has_no_upper_bound() {
        let mut vars = variables!();
        let x = vars.add(variable().min(0));
        let y = vars.add(variable().clamp(0, 3));

        let result = vars
            .maximise(y - x)
            .using(microlp)
            .with_sos1(x + 2 * y)
            .solve();

        assert!(matches!(result, Err(ResolutionError::Str(_))));
    }

    #[test]
    fn rejects_a_set_of_type_2_with_a_repeated_weight() {
        let mut vars = variables!();
        let points = vars.add_vector(variable().clamp(0, 1), 3);

        let result = vars
            .maximise(points[0] + points[1] + points[2])
            .using(microlp)
            .with_sos2(points[0] + points[1] + 2 * points[2])
            .solve();

        assert!(matches!(result, Err(ResolutionError::Str(_))));
    }

    #[test]
    fn has_no_dual_values_with_integer_variables() {
        let mut vars = variables!();
        let x = vars.add(variable().integer().clamp(0, 10));
        let mut model = vars.maximise(x).using(microlp);
        let limit = model.add_constraint((2 * x) << 7);

        let mut solution = model.solve().unwrap();

        assert_eq!(solution.value(x), 3.);
        assert!(solution.compute_dual().dual(limit).is_nan());
    }

    #[test]
    fn uses_an_initial_mip_solution() {
        let mut vars = variables!();
        let a = vars.add(variable().integer().clamp(0, 10));
        let b = vars.add(variable().integer().clamp(0, 10));

        let solution = vars
            .minimise(3 * a + 4 * b)
            .using(microlp)
            .with((a + 2 * b) >> 5)
            .with((3 * a + b) >> 4)
            .with_initial_solution([(a, 3.0), (b, 1.0)])
            .with_mip_gap(0.5)
            .unwrap()
            .solve()
            .unwrap();

        assert!(matches!(solution.status(), SolutionStatus::GapLimit));
        assert_eq!((solution.value(a), solution.value(b)), (3.0, 1.0));
    }

    #[test]
    fn reports_a_time_limit_hit_before_any_solution() {
        let mut vars = variables!();
        let x = vars.add(variable().clamp(0, 2));
        let y = vars.add(variable().clamp(1, 3));
        // A zero time limit stops microlp before it can solve the relaxation,
        // so there is no feasible solution to read values from.
        let result = vars
            .maximise(x + y)
            .using(microlp)
            .with((2 * x + y) << 4)
            .with_time_limit(0)
            .solve();
        assert!(matches!(result, Err(ResolutionError::Other(_))));
    }

    #[test]
    fn can_solve_with_gap_limit() {
        let (status_optimal, value_optimal) = knapsack_value(None);
        let (status_suboptimal, value_suboptimal) = knapsack_value(Some(0.5));

        assert!(matches!(status_optimal, SolutionStatus::Optimal));
        assert!(matches!(status_suboptimal, SolutionStatus::GapLimit));
        assert!(value_suboptimal <= value_optimal);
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

        let mut model = prob_vars.maximise(objective.clone()).using(microlp);

        if let Some(gap) = mipgap {
            model = model.with_mip_gap(gap).unwrap();
        }

        model.add_constraint(constraint.leq(budget));

        let solution = model.solve().unwrap();

        // For this example we're interested only in the total value, not in the objects selected
        (solution.status(), objective.eval_with(&solution))
    }
}
