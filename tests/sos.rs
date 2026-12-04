use float_eq::assert_float_eq;

use good_lp::{
    Expression, ModelWithSOS1, ModelWithSOS2, Solution, Solver, SolverModel, constraint, variable,
    variables,
};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::*;

/// The set holds the variables it is given, and only them: `x` and `z` are in
/// it, `y` is not. No constraint mentions them. The optimum is `y = z = 1`;
/// a set on `x` and `y` would give `x = z = 1`, and no set `x = y = z = 1`.
#[allow(dead_code)]
fn sos1_holds_the_variables_it_is_given_for_solver<S: Solver>(solver: S)
where
    S::Model: ModelWithSOS1,
{
    let mut vars = variables!();
    let x = vars.add(variable().clamp(0, 1));
    let y = vars.add(variable().clamp(0, 1));
    let z = vars.add(variable().clamp(0, 1));

    let solution = vars
        .maximise(2 * x + y + 3 * z)
        .using(solver)
        .with_sos1(x + 2 * z)
        .solve()
        .unwrap();

    assert_float_eq!(solution.value(x), 0., abs <= 1e-6);
    assert_float_eq!(solution.value(y), 1., abs <= 1e-6);
    assert_float_eq!(solution.value(z), 1., abs <= 1e-6);
}

/// A piecewise-linear cost through (0, 0), (1, 3), (2, 1) and (3, 4), with one
/// variable per point, read at x = 1.5. The answer is halfway between (1, 3)
/// and (2, 1), a cost of 2. Without the set, mixing (0, 0) and (2, 1) gives a
/// cost of 0.75 that the function never has.
#[allow(dead_code)]
fn sos2_keeps_the_solution_on_one_segment_for_solver<S: Solver>(solver: S)
where
    S::Model: ModelWithSOS2,
{
    let costs = [0., 3., 1., 4.];
    let mut vars = variables!();
    let points = vars.add_vector(variable().clamp(0, 1), costs.len());
    let weighted =
        |weights: [f64; 4]| -> Expression { points.iter().zip(weights).map(|(&p, w)| w * p).sum() };
    let cost = weighted(costs);
    let x = weighted([0., 1., 2., 3.]);
    let mut model = vars.minimise(cost.clone()).using(solver);
    model.add_constraint(constraint!(weighted([1.; 4]) == 1));
    model.add_constraint(constraint!(x == 1.5));
    // The points are given out of order: the order of a set comes from the
    // weights.
    model.add_sos2(points[2] * 3 + points[0] + points[3] * 4 + points[1] * 2);

    let solution = model.solve().unwrap();

    assert_float_eq!(solution.eval(&cost), 2., abs <= 1e-6);
    assert_float_eq!(solution.value(points[0]), 0., abs <= 1e-6);
    assert_float_eq!(solution.value(points[1]), 0.5, abs <= 1e-6);
    assert_float_eq!(solution.value(points[2]), 0.5, abs <= 1e-6);
    assert_float_eq!(solution.value(points[3]), 0., abs <= 1e-6);
}

macro_rules! sos1_test {
    ($([$solver_feature:literal, $solver:expr])*) => {
        #[test]
        #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
        fn sos1_holds_the_variables_it_is_given() {
            $(
                #[cfg(feature = $solver_feature)]
                sos1_holds_the_variables_it_is_given_for_solver($solver);
            )*
        }
    };
}

sos1_test!(
    ["coin_cbc", good_lp::coin_cbc]
    ["lpsolve", good_lp::lp_solve]
    ["microlp", good_lp::microlp]
);

macro_rules! sos2_test {
    ($([$solver_feature:literal, $solver:expr])*) => {
        #[test]
        #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
        fn sos2_keeps_the_solution_on_one_segment() {
            $(
                #[cfg(feature = $solver_feature)]
                sos2_keeps_the_solution_on_one_segment_for_solver($solver);
            )*
        }
    };
}

sos2_test!(
    ["coin_cbc", good_lp::coin_cbc]
    ["lpsolve", good_lp::lp_solve]
    ["microlp", good_lp::microlp]
);
