use linfa::prelude::*;
use linfa_linear::{FittedLinearRegression, LinearRegression};
use ndarray::{Array1, Array2};

pub fn run() -> FittedLinearRegression<f64> {
    let x = Array2::from_shape_vec((5, 1), vec![1., 2., 3., 4., 5.]).unwrap();
    let y = Array1::from_iter(vec![2., 4., 6., 8., 10.]);

    let dataset = Dataset::new(x, y);

    let model = LinearRegression::default()
        .fit(&dataset)
        .expect("params estimate failed");

    println!("Model coefficients: {:?}", model.params());
    println!("Model intercept: {:?}", model.intercept());

    model
}