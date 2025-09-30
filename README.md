# DDoS Detection using Spiking Neural Networks

## Overview

This project implements a DDoS (Distributed Denial of Service) attack detection system using Spiking Neural Networks (SNNs). The implementation is contained in a Jupyter notebook that demonstrates the complete machine learning pipeline from data preprocessing to model evaluation.

## Project Description

The notebook implements a comprehensive DDoS detection system that:

- Downloads and preprocesses IoT network traffic data
- Implements a Spiking Neural Network using the Norse library
- Trains the model to classify network traffic as normal or DDoS attacks
- Evaluates model performance with various metrics and visualizations

## Features

- **Data Processing**: Automatic dataset download and preprocessing
- **Feature Engineering**: Standard scaling and normalization of network traffic features
- **Model Architecture**: Custom Spiking Neural Network implementation
- **Training Pipeline**: Complete training loop with loss and accuracy tracking
- **Evaluation Metrics**: Comprehensive model evaluation including:
  - Confusion Matrix
  - Classification Report
  - ROC Curves
  - Precision, Recall, and F1-Score visualization
- **Model Persistence**: Save and load trained models

## Requirements

### Python Libraries

```
pandas
torch
sklearn
norse
matplotlib
seaborn
google-colab (for Colab environment)
gdown
```

### Installation

If running in Google Colab, the notebook will automatically install required packages:

```bash
pip install gdown
pip install norse
```

For local execution, install dependencies:

```bash
pip install pandas torch scikit-learn norse matplotlib seaborn gdown
```

## Dataset

The project uses the IoT SNN Game Theory dataset, which contains network traffic features for DDoS detection. The dataset is automatically downloaded using Google Drive integration.

**Dataset Features:**

- Network traffic characteristics
- Labeled data (normal vs. DDoS attacks)
- Preprocessed IoT network data

## Model Architecture

The Spiking Neural Network consists of:

- **Input Layer**: Accepts network traffic features
- **Hidden Layer**: 64 neurons (configurable)
- **Output Layer**: Number of classes based on dataset
- **Activation**: ReLU activation functions
- **Optimizer**: Adam optimizer with learning rate 0.001
- **Loss Function**: CrossEntropyLoss for multi-class classification

## Usage

### Running the Notebook

1. **Environment Setup**: Execute the first cell to mount Google Drive (if using Colab)

2. **Data Download**: Run the data download cells to fetch the dataset

3. **Data Preprocessing**: Execute preprocessing cells to clean and prepare the data

4. **Model Training**: Run the training cells to train the SNN model

5. **Evaluation**: Execute evaluation cells to generate performance metrics

### Key Components

#### Data Preprocessing

```python
# Data loading and cleaning
df = pd.read_csv("iot_snn_game_theory.csv")
df.dropna(inplace=True)

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

#### Model Definition

```python
class SNNModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SNNModel, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
```

#### Training Loop

```python
# Training configuration
num_epochs = 10
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.CrossEntropyLoss()
```

## Results and Evaluation

The notebook generates several visualizations and metrics:

### Performance Metrics

- **Training Loss**: Tracks model convergence over epochs
- **Training Accuracy**: Monitors classification accuracy during training
- **Confusion Matrix**: Shows classification performance per class
- **ROC Curves**: Demonstrates model discrimination ability
- **Classification Report**: Detailed precision, recall, and F1-scores

### Visualizations

- Training loss and accuracy plots
- Confusion matrix heatmap
- ROC curves for multi-class classification
- Per-class performance bar charts

## File Structure

```
DDoS Detection/
├── Copy_of_crypto.ipynb    # Main notebook with complete implementation
├── README.md               # This documentation file
└── Generated Files:
    ├── snn_model.pth          # Saved trained model
    ├── model_performance_epochs.png
    ├── roc_curve.png
    └── classification_report.png
```

## Model Performance

The model typically achieves:

- Training accuracy tracking over 10 epochs
- Multi-class classification capability
- Comprehensive evaluation metrics for DDoS detection scenarios

## Customization

### Hyperparameter Tuning

- Modify `hidden_size` to adjust model complexity
- Change `num_epochs` for different training durations
- Adjust `learning_rate` in the Adam optimizer
- Modify `batch_size` in DataLoader

### Model Architecture

- Add more hidden layers for deeper networks
- Implement different activation functions
- Experiment with different SNN architectures using Norse

## Troubleshooting

### Common Issues

1. **Memory Issues**: Reduce batch size if encountering memory errors
2. **Convergence Problems**: Adjust learning rate or increase epochs
3. **Data Loading**: Ensure proper file paths and Google Drive access

### Performance Optimization

- Use GPU acceleration when available
- Implement data augmentation for better generalization
- Consider ensemble methods for improved accuracy

## Future Enhancements

- Integration with real-time network monitoring
- Implementation of more sophisticated SNN architectures
- Hyperparameter optimization using grid search
- Deployment as a web service or API
- Support for additional attack types beyond DDoS

## Contributing

When contributing to this project:

1. Ensure proper documentation of new features
2. Add appropriate unit tests for new functionality
3. Follow existing code style and conventions
4. Update this README for significant changes

## License

This project is intended for educational and research purposes. Please ensure compliance with relevant data usage policies and regulations when using network traffic data.

## References

- Norse: A library for deep learning with spiking neural networks
- PyTorch: Deep learning framework
- scikit-learn: Machine learning library for preprocessing and evaluation
