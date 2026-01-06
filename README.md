# Gradient Descent Visualizer

Interactive visualization of gradient descent optimization algorithms. Demonstrates learning dynamics, convergence behavior, and parameter updates for machine learning education.

## Features

- **Dual Algorithm Implementation**:
  - **Perceptron Learning Rule**: Classic binary classifier with step activation
  - **Gradient Descent Delta Rule**: Continuous optimization with sigmoid activation
  
- **Comprehensive Experimentation**:
  - Multiple learning rate comparisons (0.01, 0.05, 0.1, 0.5, 1.0)
  - Activation function analysis
  - Training vs testing accuracy evaluation
  - Regularization techniques (L2)
  
- **Educational Features**:
  - From-scratch implementations
  - Detailed theoretical explanations
  - Performance comparisons
  - Iris dataset integration

## Algorithms

### 1. Perceptron Learning Rule

A linear binary classifier that updates weights based on prediction errors:

```python
weight_update = learning_rate * (target - prediction) * input
```

**Characteristics**:
- Step activation function (0 or 1)
- Guaranteed convergence for linearly separable data
- Simple and intuitive learning process
- Works well for binary classification

### 2. Gradient Descent Delta Rule

Uses gradient descent to minimize error by continuous weight updates:

```python
weight_update = learning_rate * (error * input)
error = target - sigmoid(prediction)
```

**Characteristics**:
- Sigmoid activation function (smooth, differentiable)
- Handles non-linearly separable data
- More robust to noise
- Converges to local minima

## Dataset

### Iris Dataset
- **Source**: UCI Machine Learning Repository
- **Instances**: 150 samples
- **Classes**: 3 (Iris-setosa, Iris-versicolor, Iris-virginica)
- **Features**: 4 numeric attributes
  - Sepal length (cm)
  - Sepal width (cm)
  - Petal length (cm)
  - Petal width (cm)

## Requirements

```
numpy
pandas
scikit-learn
jupyter
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/shahbaz-awan/gradient-descent-visualizer.git
cd gradient-descent-visualizer
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running in Jupyter Notebook

1. Launch Jupyter Notebook:
```bash
jupyter notebook
```

2. Open `Gradien Decent.ipynb`

3. Run all cells to see:
   - Model training on Iris dataset
   - Learning rate experiments
   - Accuracy comparisons
   - Theoretical insights

### Key Results

**Best Performance**:
- **Perceptron**: ~34% training accuracy, ~30% testing accuracy
- **Gradient Descent**: ~67.5% training accuracy, ~63.3% testing accuracy

**Learning Rate Impact**:
- Lower rates (0.01): Better convergence for Gradient Descent
- Higher rates (0.5-1.0): Similar performance across both algorithms
- Optimal: 0.01 for Gradient Descent

## Project Structure

```
gradient-descent-visualizer/
│
├── Gradien Decent.ipynb    # Main Jupyter notebook
├── iris.data               # Iris dataset (main)
├── bezdekIris.data         # Iris dataset (alternative)
├── iris.names              # Dataset documentation
├── Index                   # Dataset index file
├── iris.zip                # Compressed dataset
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Implementation Details

### Data Preprocessing

```python
# Normalization
X_normalized = (X - X.mean()) / X.std()

# Train-test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
```

### Training Process

1. **Weight Initialization**: Random small values for stability
2. **Iterative Updates**: 100-1000 epochs depending on configuration
3. **Error Computation**: Compare predictions with targets
4. **Weight Adjustment**: Apply learning rate and regularization
5. **Evaluation**: Test on unseen data

### Regularization

Both algorithms include L2 regularization to prevent overfitting:

```python
weight_update = learning_rate * (error * input - reg_lambda * weights)
```

## Experimental Results

### Learning Rate Comparison

| Learning Rate | Perceptron Accuracy | Gradient Descent Accuracy |
|--------------|-------------------|--------------------------|
| 0.01         | 30%               | **63.3%**                |
| 0.05         | 30%               | 30%                      |
| 0.1          | 30%               | 30%                      |
| 0.5          | 30%               | 33.3%                    |
| 1.0          | 30%               | 33.3%                    |

### Key Observations

1. **Gradient Descent superiority**: Better handles non-linearly separable Iris classes
2. **Learning rate sensitivity**: Lower rates (0.01) perform better for Gradient Descent
3. **Regularization benefits**: Prevents overfitting and improves generalization
4. **Normalization importance**: Essential for numerical stability

## Theory

### Why Gradient Descent Outperforms Perceptron?

1. **Activation Function**: Sigmoid allows learning non-linear patterns
2. **Error Gradient**: Continuous updates based on error magnitude
3. **Smoothness**: No binary decisions, smoother convergence
4. **Flexibility**: Can approximate complex decision boundaries

### Perceptron Limitations

- Only works for linearly separable data
- Binary decisions (no confidence scores)
- Cannot learn XOR-like patterns
- Sensitive to outliers

### Gradient Descent Advantages

- Handles non-linear separability
- Probability-based outputs
- More robust to noise
- Foundation for neural networks

## Educational Topics Covered

### Theoretical Questions Answered

1. **Perceptron vs Gradient Descent**: Comparison of convergence properties
2. **Activation Function Impact**: How choice affects learning
3. **Learning Rate Adjustment**: Strategies for optimization
4. **Train-Test Split**: Why 80/20 is standard
5. **Implementation Challenges**: Common pitfalls and solutions
6. **Algorithm Strengths**: When to use each approach

## Customization

### Change Number of Epochs

```python
perceptron = Perceptron(learning_rate=0.01, n_iterations=2000)
```

### Modify Regularization

```python
perceptron = Perceptron(learning_rate=0.01, reg_lambda=0.001)
```

### Experiment with Different Datasets

Replace the Iris dataset loading with your own CSV:

```python
data = pd.read_csv("your_dataset.csv")
```

## Performance Tips

1. **Normalize Features**: Always normalize for faster convergence
2. **Small Learning Rates**: Start with 0.01 and adjust
3. **Regularization**: Use L2 regularization to prevent overfitting
4. **Random Seed**: Set for reproducible results
5. **Multiple Runs**: Average results over several runs

## Future Enhancements

- Interactive visualizations with matplotlib/plotly
- Loss curve plotting during training
- Decision boundary visualization
- Animation of weight updates
- Support for multi-class classification
- Mini-batch gradient descent
- Momentum and Adam optimizer
- Learning rate scheduling

## License

This project is open source and available for educational purposes.

## Author

Shahbaz Awan

## References

- Fisher, R.A. (1936). "The use of multiple measurements in taxonomic problems"
- UCI Machine Learning Repository - Iris Dataset
- Pattern Classification and Scene Analysis (Duda & Hart, 1973)

## Acknowledgments

- Dataset: UCI Machine Learning Repository
- Inspiration: Classic machine learning algorithms
- Educational value: Understanding optimization from first principles
