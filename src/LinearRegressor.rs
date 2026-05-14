use std::io::{self, Write};

struct LinearRegressor {
    slope: f64,
    intercept: f64,
}

impl LinearRegressor {
    pub fn new() -> LinearRegressor {
        let mut input = String::new();

        print!("Please enter the length of Arrays : ");
        io::stdout().flush().expect("Failed to flush stdout");
        io::stdin().read_line(&mut input).expect("Failed to read length");
        let len: usize = input.trim().parse().expect("Please enter the length of array");
        input.clear();

        let mut x = Vec::with_capacity(len);
        for i in 0..len {
            print!("Enter the {} value of X: ", i);
            io::stdout().flush().expect("Failed to flush stdout");
            io::stdin().read_line(&mut input).expect("Failed to read x value");
            let val: f64 = input.trim().parse().expect("Please enter the x value");
            x.push(val);
            input.clear();
        }

        let mut y = Vec::with_capacity(len);
        for i in 0..len {
            print!("Enter the {} value of Y: ", i);
            io::stdout().flush().expect("Failed to flush stdout");
            io::stdin().read_line(&mut input).expect("Failed to read y value");
            let val: f64 = input.trim().parse().expect("Please enter the y value");
            y.push(val);
            input.clear();
        }

        let (slope, intercept) = Self::linear_regression(&x, &y);
        LinearRegressor {
            slope,
            intercept,
        }
    }

    pub fn linear_regression(x: &[f64], y: &[f64]) -> (f64, f64) {
        let n = x.len() as f64;
        let mut sum_x = 0.0;
        let mut sum_y = 0.0;

        for i in 0..x.len() {
            sum_x += x[i];
            sum_y += y[i];
        }

        let mut sum_x_x_y_y = 0.0;
        let mut sum_x_x = 0.0;
        let xm = sum_x / n;
        let ym = sum_y / n;

        for i in 0..x.len() {
            sum_x_x_y_y += (x[i] - xm) * (y[i] - ym);
            sum_x_x += (x[i] - xm) * (x[i] - xm);
        }

        let m = sum_x_x_y_y / sum_x_x;
        let c = ym - m * xm;

        (m, c)
    }

    pub fn predict(&self, new_x: f64) -> f64 {
        self.slope * new_x + self.intercept
    }
}

fn main() {
    let regressor = LinearRegressor::new();
    println!("m = {}, c = {}", regressor.slope, regressor.intercept);

    println!("Enter a value to predict: ");
    let mut input = String::new();
    io::stdin().read_line(&mut input).expect("Failed to read the input");
    let x_in: f64 = input.trim().parse().expect("Please enter a numeric value");
    let prediction = regressor.predict(x_in);
    println!("The Prediction for input {} is {}", x_in, prediction);
}
