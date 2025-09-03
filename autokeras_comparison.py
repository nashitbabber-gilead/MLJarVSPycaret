"""
AutoKeras Comparison Script
AutoKeras - Neural Architecture Search (NAS) focused AutoML for deep learning
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')
import time

def create_dataset():
    """Create a dummy classification dataset for comparison"""
    X, y = make_classification(
        n_samples=5000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        n_clusters_per_class=2,
        weights=[0.7, 0.3],
        flip_y=0.05,
        random_state=42
    )
    
    feature_names = [f'feature_{i}' for i in range(20)]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    return df

def run_autokeras_experiment():
    """Run AutoKeras experiment focusing on neural architecture search"""
    print("="*80)
    print("AUTOKERAS EXPERIMENT (Neural Architecture Search)")
    print("="*80)
    
    # Create dataset
    df = create_dataset()
    print(f"Dataset shape: {df.shape}")
    print(f"Class distribution: {df['target'].value_counts().to_dict()}")
    
    # Prepare data
    X = df.drop('target', axis=1).values
    y = df['target'].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    try:
        import autokeras as ak
        import tensorflow as tf
        
        print("\n1. AutoKeras Focus Areas:")
        print("   - Neural Architecture Search (NAS)")
        print("   - Deep Learning models")
        print("   - Automated neural network design")
        print("   - Keras/TensorFlow backend")
        print("   - Image, Text, and Structured data")
        
        print("\n2. Available Model Types:")
        print("   - StructuredDataClassifier (Tabular)")
        print("   - ImageClassifier")
        print("   - TextClassifier")
        print("   - TimeseriesForecaster")
        print("   - Multi-modal models")
        
        print("\n3. Running AutoKeras StructuredDataClassifier...")
        print("   Configuration:")
        print("   - Max trials: 10")
        print("   - Epochs per trial: 50")
        print("   - Objective: accuracy")
        print("   - Tuner: Bayesian Optimization")
        
        start_time = time.time()
        
        # Initialize AutoKeras classifier
        clf = ak.StructuredDataClassifier(
            column_names=None,
            column_types=None,
            num_classes=None,  # Auto-inferred
            multi_label=False,
            loss=None,  # Auto-selected
            metrics=['accuracy'],
            project_name='autokeras_classification',
            max_trials=10,  # Number of different models to try
            directory='autokeras_models',
            objective='val_accuracy',
            tuner='bayesian',  # Can be 'random', 'bayesian', 'hyperband'
            overwrite=True,
            seed=42
        )
        
        # Fit the model
        clf.fit(
            X_train, 
            y_train,
            epochs=50,
            validation_split=0.2,
            verbose=1
        )
        
        train_time = time.time() - start_time
        print(f"\nTraining completed in {train_time:.2f} seconds")
        
        # Evaluate the model
        print("\n4. Model Evaluation:")
        y_pred = clf.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"   Test Accuracy: {accuracy:.4f}")
        
        # Get the best model
        print("\n5. Best Model Architecture:")
        model = clf.export_model()
        print("\nModel Summary:")
        model.summary()
        
        # Search space info
        print("\n6. Neural Architecture Search:")
        print("   ✓ Automatic layer selection")
        print("   ✓ Automatic activation functions")
        print("   ✓ Automatic optimizer selection")
        print("   ✓ Automatic learning rate tuning")
        print("   ✓ Automatic dropout rates")
        print("   ✓ Automatic batch normalization")
        
        # Tuning methods
        print("\n7. Hyperparameter Optimization:")
        print("   ✓ Bayesian Optimization (default)")
        print("   ✓ Random Search")
        print("   ✓ Hyperband")
        print("   ✓ Keras Tuner backend")
        print("   ⚠️ No Optuna integration")
        print("   ⚠️ No tree-based models (LightGBM, XGBoost)")
        
        # AutoKeras blocks
        print("\n8. Building Blocks (for custom pipelines):")
        print("   ✓ DenseBlock")
        print("   ✓ RNNBlock")
        print("   ✓ ConvBlock")
        print("   ✓ ResNetBlock")
        print("   ✓ XceptionBlock")
        print("   ✓ Transformer blocks")
        
        # Data preprocessing
        print("\n9. Automatic Preprocessing:")
        print("   ✓ Normalization")
        print("   ✓ Categorical encoding")
        print("   ✓ Missing value handling")
        print("   ✓ Feature scaling")
        print("   ✓ Data augmentation (for images)")
        
        # Production features
        print("\n10. Production Features:")
        print("   ✓ TensorFlow SavedModel format")
        print("   ✓ TensorFlow Lite conversion")
        print("   ✓ TensorFlow.js export")
        print("   ✓ ONNX conversion (via tf2onnx)")
        print("   ✓ Model quantization")
        print("   ✓ GPU acceleration")
        
        # Advanced features
        print("\n11. Advanced Features:")
        print("   ✓ Custom loss functions")
        print("   ✓ Custom metrics")
        print("   ✓ Transfer learning")
        print("   ✓ Multi-GPU training")
        print("   ✓ Mixed precision training")
        print("   ✓ Early stopping")
        
        # Limitations
        print("\n12. Limitations for Tabular Data:")
        print("   ✗ No LightGBM support")
        print("   ✗ No XGBoost support")
        print("   ✗ No Random Forest")
        print("   ✗ Focus only on neural networks")
        print("   ✗ May be overkill for simple tabular data")
        
        # Use cases
        print("\n13. Best Use Cases:")
        print("   ✓ Complex non-linear relationships")
        print("   ✓ Large datasets (100K+ samples)")
        print("   ✓ Multi-modal data")
        print("   ✓ When deep learning is preferred")
        print("   ✓ Image and text classification")
        
        print("\n" + "="*80)
        print("AUTOKERAS SUMMARY")
        print("="*80)
        print("✓ Focus: Neural Architecture Search")
        print("✓ Backend: TensorFlow/Keras")
        print("✓ Trials conducted: 10")
        print("✓ Best accuracy: {:.4f}".format(accuracy))
        print("✓ Tree-based models: Not supported")
        print("✓ Optuna support: No")
        print("✓ Production deployment: TensorFlow ecosystem")
        print("✓ Best for: Deep learning tasks")
        print("✗ Not ideal for: Traditional ML on tabular data")
        
    except ImportError as e:
        print(f"\nError: AutoKeras is not installed. Please install it using:")
        print("pip install autokeras")
        print(f"Error details: {e}")
    except Exception as e:
        print(f"\nError during AutoKeras experiment: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_autokeras_experiment()