//! Internal adaptation of Kurbo's curve fitting and root solvers.

mod fit;
mod solvers;

pub(crate) use fit::{fit_to_bezpath, fit_to_bezpath_opt};
pub(crate) use solvers::{factor_quartic_inner, solve_cubic};
