use float_eq::assert_float_eq;

use good_lp::{ModelWithSOS1, Solution, Solver, SolverModel, variable, variables};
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
