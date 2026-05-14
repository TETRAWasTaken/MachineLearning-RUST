use linfa::prelude::Predict;
use ndarray::Array2;

mod linear_reg;
mod pca;

fn main() {
    /*
    let model = linear_reg::run();

    let val = Array2::from_shape_vec((1, 1), vec![6.0]).unwrap();
    let prediction = model.predict(&val);

    println!("Prediction for 6.0: {:?}", prediction);
    */
    
    pca::main();
}
