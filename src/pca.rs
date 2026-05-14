use matrixmultiply::dgemm;
use nalgebra::Matrix2;
use std::io::{self, Write};

struct PCA {
    projected_data: Vec<(f64, f64)>,
    vec1: Vec<f64>,
    vec2: Vec<f64>,
    evr1: f64,
    evr2: f64
}

impl PCA {
    pub fn new(mut X: Vec<f64>, mut y: Vec<f64>) -> PCA {

        // Step 1 - Calculate Mean
        let xmean = Self::calculate_mean(&X);
        let ymean = Self::calculate_mean(&y);

        // Step 2 - Mean Centring of Data
        for i in X.iter_mut() {
            *i -= xmean;
        }
        for i in y.iter_mut() {
            *i -= ymean;
        }
        
        // Step 3 - Find Covariance Matrix
        let cov_mat = Self::create_covariancemat(&X, &y);

        // Step 4 - Eigen Values and Eigen Vectors
        let matrix = Matrix2::new(
            cov_mat[0], cov_mat[1],
            cov_mat[2], cov_mat[3]
        );
        let eig = matrix.symmetric_eigen();
        let eigenvalues = eig.eigenvalues;
        let eigenvectors = eig.eigenvectors;

        // Step 5 - Calculate Explained Variance Ratio
        let total_variance: f64 = eigenvalues.iter().sum();
        let evr1 = eigenvalues[0] / total_variance;
        let evr2 = eigenvalues[1] / total_variance;

        // Step 6 - Project Data onto Principal Components
        // Find index of the maximum eigenvalue
        let max_eigen_idx = if eigenvalues[0] >= eigenvalues[1] { 0 } else { 1 };
        let principal_component = eigenvectors.column(max_eigen_idx);

        let projected_data = X.iter().zip(y.iter())
            .map(|(&x_val, &y_val)| {
                let dot_product = x_val * principal_component[0] + y_val * principal_component[1];
                // Projecting onto the first principal component
                (dot_product, 0.0)
            })
            .collect();

        PCA {
            projected_data,
            vec1: eigenvectors.column(0).iter().copied().collect(),
            vec2: eigenvectors.column(1).iter().copied().collect(),
            evr1,
            evr2,
        }
    }

    pub fn calculate_mean(x: &Vec<f64>) -> f64 {
        let mut sum: f64 = 0.0;
        for i in x.iter() {
            sum += i;
        }
        sum / x.len() as f64
    }

    pub fn create_covariancemat(x: &Vec<f64>, y: &Vec<f64>) -> Vec<f64> {
        let n = x.len();
        let mut cov_mat = vec![0.0; 4];
        let data: Vec<f64> = x.iter().chain(y.iter()).copied().collect();

        unsafe {
            dgemm(
                2, n, 2,
                1.0 / (n as f64 - 1.0),
                data.as_ptr(), n as isize,
                1,
                data.as_ptr(), 1,
                n as isize,
                0.0,
                cov_mat.as_mut_ptr(), 2,
                1,
            );
        }
        cov_mat
    }
}

pub fn main() {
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
    let pca = PCA::new(x, y);

    println!("\nProjected Data (PC1):");
    for (i, point) in pca.projected_data.iter().enumerate() {
        println!("Point {}: {:.4}", i, point.0);
    }

    println!("\nPrincipal Components:");
    println!("PC1: {:?} EVR: {:.4}", pca.vec1, pca.evr1);
    println!("PC2: {:?} EVR: {:.4}", pca.vec2, pca.evr2);
}
