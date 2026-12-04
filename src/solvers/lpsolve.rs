//! lp_solve is a free ([LGPL](https://lpsolve.sourceforge.net/5.5/LGPL.htm)) linear (integer) programming solver written in C and based on the revised simplex method.
//! good_lp uses the [lpsolve crate](https://docs.rs/lpsolve/) to call lpsolve. You will need a C compiler, but you won't have to install any additional library.
use crate::solvers::{
    ObjectiveDirection, ResolutionError, Solution, SolutionStatus, SolverModel, WithTimeLimit,
};
use crate::variable::UnsolvedProblem;
use crate::{Constraint, Variable};
use crate::{
    ModelWithSOS1, ModelWithSOS2, affine_expression_trait::IntoAffineExpression,
    constraint::ConstraintReference,
};
use lpsolve::{ConstraintType, Problem, SOSType, SolveStatus};
use std::convert::TryInto;
use std::ffi::CString;
use std::os::raw::c_int;

fn expr_to_scatter_vec<E: IntoAffineExpression>(expr: E) -> (Vec<f64>, Vec<c_int>, f64) {
    let constant = expr.constant();
    let mut indices: Vec<c_int> = vec![];
    let mut coefficients = vec![];
    for (var, coeff) in expr.linear_coefficients() {
        indices.push(col_num(var));
        coefficients.push(coeff);
    }
    (coefficients, indices, constant)
}

fn to_c(i: usize) -> c_int {
    i.try_into().expect("Too many variables.")
}

fn col_num(var: Variable) -> c_int {
    to_c(var.index() + 1)
}

/// The [lp_solve](http://lpsolve.sourceforge.net/5.5/) open-source solver library.
/// lp_solve is released under the LGPL license.
pub fn lp_solve(to_solve: UnsolvedProblem) -> LpSolveProblem {
    let UnsolvedProblem {
        objective,
        direction,
        variables,
    } = to_solve;

    // It looks like the lp_solve rust binding doesn't expose the set_maxim function
    let objective = if direction == ObjectiveDirection::Minimisation {
        objective
    } else {
        -objective
    };

    let cols = to_c(variables.len());
    let mut model = Problem::new(0, cols).expect("Unable to create problem");
    let (mut obj_coefs, mut obj_idx, _const) = expr_to_scatter_vec(objective);
    model
        .scatter_objective_function(obj_coefs.as_mut_slice(), obj_idx.as_mut_slice())
        .unwrap();
    for (i, v) in variables.into_iter().enumerate() {
        let col = to_c(i + 1);
        model.set_integer(col, v.is_integer).unwrap();
        if v.min.is_finite() || v.max.is_finite() {
            model.set_bounds(col, v.min, v.max).unwrap();
        } else {
            model.set_unbounded(col).unwrap();
        }
    }
    LpSolveProblem(model)
}

/// An lp_solve problem instance
pub struct LpSolveProblem(Problem);

impl SolverModel for LpSolveProblem {
    type Solution = LpSolveSolution;
    type Error = ResolutionError;

    fn solve(mut self) -> Result<Self::Solution, Self::Error> {
        use ResolutionError::*;
        match Problem::solve(&mut self.0) {
            SolveStatus::Unbounded => Err(Unbounded),
            SolveStatus::Infeasible => Err(Infeasible),
            SolveStatus::OutOfMemory => Err(Other("OutOfMemory")),
            SolveStatus::NotRun => Err(Other("NotRun")),
            SolveStatus::Degenerate => Err(Other("Degenerate")),
            SolveStatus::NumericalFailure => Err(Other("NumericalFailure")),
            SolveStatus::UserAbort => Err(Other("UserAbort")),
            SolveStatus::Timeout => Err(Other("Timeout")),
            SolveStatus::ProcFail => Err(Other("ProcFail")),
            SolveStatus::ProcBreak => Err(Other("ProcBreak")),
            SolveStatus::NoFeasibleFound => Err(Other("NoFeasibleFound")),
            _ => {
                let mut solution = vec![0.; self.0.num_cols() as usize];
                self.0
                    .get_solution_variables(&mut solution)
                    .ok_or(ResolutionError::Other(
                        "Failed to read solution variables from lp_solve",
                    ))?;

                Ok(LpSolveSolution {
                    problem: self.0,
                    solution,
                })
            }
        }
    }

    fn add_constraint(&mut self, constraint: Constraint) -> ConstraintReference {
        let index = self.0.num_rows().try_into().expect("too many rows");
        let mut coeffs: Vec<f64> = vec![0.; self.0.num_cols() as usize + 1];
        let is_equality = constraint.is_equality();
        let target = -constraint.expression.constant;
        for (var, coeff) in constraint.expression.linear_coefficients() {
            coeffs[var.index() + 1] = coeff;
        }
        let constraint_type = if is_equality {
            ConstraintType::Eq
        } else {
            ConstraintType::Le
        };
        let success = self
            .0
            .add_constraint(coeffs.as_mut_slice(), target, constraint_type);
        assert!(success.is_ok(), "could not add constraint. memory error.");
        ConstraintReference { index }
    }

    fn name() -> &'static str {
        "lp_solve"
    }
}

impl WithTimeLimit for LpSolveProblem {
    fn with_time_limit<T: Into<f64>>(mut self, seconds: T) -> Self {
        self.0.set_timeout(seconds.into().ceil() as i64);
        self
    }
}

impl LpSolveProblem {
    /// Adds a special ordered set of type `sos_type` over the given variables.
    fn add_sos<I: IntoAffineExpression>(&mut self, variables_and_weights: I, sos_type: SOSType) {
        let iter = variables_and_weights.linear_coefficients().into_iter();
        let (len, _) = iter.size_hint();
        let mut weights = Vec::with_capacity(len);
        let mut columns = Vec::with_capacity(len);
        for (var, weight) in iter {
            weights.push(weight);
            columns.push(col_num(var));
        }
        // lp_solve returns a wrong solution when a variable of a set has no
        // coefficient in any constraint, so the variables of the set are also
        // given a constraint that restricts nothing.
        let mut coeffs: Vec<f64> = vec![0.; self.0.num_cols() as usize + 1];
        for &column in &columns {
            coeffs[column as usize] = 1.;
        }
        let infinity = self.0.get_infinite();
        let added = self
            .0
            .add_constraint(coeffs.as_mut_slice(), infinity, ConstraintType::Le);
        assert!(added.is_ok(), "could not add constraint. memory error.");
        let name = CString::new("sos").unwrap();
        let added = self.0.add_sos_constraint(
            &name,
            sos_type,
            1,
            weights.as_mut_slice(),
            columns.as_mut_slice(),
        );
        assert!(added.is_ok(), "could not add the SOS constraint");
    }
}

impl ModelWithSOS1 for LpSolveProblem {
    fn add_sos1<I: IntoAffineExpression>(&mut self, variables: I) {
        self.add_sos(variables, SOSType::Type1);
    }
}

impl ModelWithSOS2 for LpSolveProblem {
    fn add_sos2<I: IntoAffineExpression>(&mut self, variables: I) {
        self.add_sos(variables, SOSType::Type2);
    }
}

/// A coin-cbc problem solution
pub struct LpSolveSolution {
    problem: Problem,
    solution: Vec<f64>,
}

impl LpSolveSolution {
    /// Returns the inner Coin-Cbc model
    pub fn into_inner(self) -> Problem {
        self.problem
    }
}

impl Solution for LpSolveSolution {
    fn status(&self) -> SolutionStatus {
        SolutionStatus::Optimal
    }
    fn value(&self, variable: Variable) -> f64 {
        self.solution[variable.index()]
    }
}
