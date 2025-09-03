"""
AutoGluon AutoML Comparison Script
AWS AutoGluon - Enterprise-grade AutoML with focus on deep learning and tabular data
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

def run_autogluon_experiment():
    """Run AutoGluon AutoML experiment with focus on specific models"""
    print("="*80)
    print("AUTOGLUON AUTOML EXPERIMENT (AWS)")
    print("="*80)
    
    # Create dataset
    df = create_dataset()
    print(f"Dataset shape: {df.shape}")
    print(f"Class distribution: {df['target'].value_counts().to_dict()}")
    
    # Split data
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['target'])
    
    try:
        from autogluon.tabular import TabularPredictor, TabularDataset
        
        print("\n1. AutoGluon Presets (Production Modes):")
        presets = {
            'best_quality': 'Best predictive accuracy (slowest)',
            'high_quality': 'Good accuracy with faster inference',
            'good_quality': 'Good accuracy with fast inference', 
            'medium_quality': 'Medium accuracy (recommended for production)',
            'optimize_for_deployment': 'Optimized for deployment',
            'ignore_text': 'Ignore text features'
        }
        
        for preset, description in presets.items():
            print(f"   - {preset}: {description}")
        
        # Configure specific models to test
        print("\n2. Models to test:")
        hyperparameters = {
            'GBM': [
                {'extra_trees': True, 'ag_args': {'name_suffix': 'XT'}},
                {},  # Default GBM (LightGBM)
            ],
            'XGB': {},  # XGBoost
            'CAT': {},  # CatBoost
            'RF': {},   # Random Forest
            'XT': {},   # Extra Trees
            'NN_TORCH': {},  # Neural Network (PyTorch)
            'FASTAI': {},    # FastAI Neural Network
        }
        
        print("   - LightGBM (GBM)")
        print("   - XGBoost")
        print("   - CatBoost") 
        print("   - Random Forest")
        print("   - Extra Trees")
        print("   - Neural Networks (PyTorch)")
        print("   - FastAI Neural Networks")
        
        # Train with medium_quality preset for production balance
        print("\n3. Training AutoGluon with 'medium_quality' preset...")
        start_time = time.time()
        
        predictor = TabularPredictor(
            label='target',
            problem_type='binary',
            eval_metric='accuracy',
            path='AutoGluon_models',
            verbosity=2
        )
        
        predictor.fit(
            train_data=train_df,
            time_limit=300,  # 5 minutes
            presets='medium_quality',
            hyperparameters=hyperparameters,
            num_bag_folds=5,  # Bagging folds
            num_bag_sets=1,   # Bagging sets
            num_stack_levels=1,  # Stacking levels
            auto_stack=True,
            hyperparameter_tune_kwargs={
                'scheduler': 'local',
                'searcher': 'auto',  # Can be 'bayesopt' for Bayesian optimization
                'num_trials': 5,
            },
            keep_only_best=False,  # Keep all models for analysis
            save_space=False
        )
        
        train_time = time.time() - start_time
        print(f"Training completed in {train_time:.2f} seconds")
        
        # Evaluate
        print("\n4. Model Evaluation:")
        predictions = predictor.predict(test_df)
        accuracy = accuracy_score(test_df['target'], predictions)
        print(f"Test Accuracy: {accuracy:.4f}")
        
        # Get leaderboard
        print("\n5. Model Leaderboard:")
        leaderboard = predictor.leaderboard(test_df, silent=True)
        print(leaderboard[['model', 'score_test', 'score_val', 'pred_time_test', 'fit_time']])
        
        # Feature importance
        print("\n6. Feature Importance:")
        importance = predictor.feature_importance(test_df)
        print(importance.head(10))
        
        # Model info
        print("\n7. Best Model Details:")
        best_model = predictor.get_model_best()
        print(f"Best model: {best_model}")
        model_info = predictor.info()
        print(f"Number of models trained: {model_info['num_models_trained']}")
        
        # Hyperparameter optimization options
        print("\n8. Hyperparameter Optimization Methods:")
        print("   ✓ Random Search")
        print("   ✓ Bayesian Optimization (bayesopt)")
        print("   ✓ Hyperband")
        print("   ✓ Ray Tune integration")
        print("   ⚠️ No native Optuna support")
        
        # Ensemble capabilities
        print("\n9. Ensemble Methods:")
        print("   ✓ Bagging (multi-fold)")
        print("   ✓ Stacking (multi-level)")
        print("   ✓ Weighted ensemble")
        print("   ✓ Automatic ensemble selection")
        
        # Production features
        print("\n10. Production Features:")
        print("   ✓ Model distillation")
        print("   ✓ Feature pruning")
        print("   ✓ Model compression")
        print("   ✓ Deployment optimization preset")
        print("   ✓ Inference optimization")
        print("   ✓ GPU support for deep learning")
        print("   ✓ Distributed training support")
        
        # Advanced features
        print("\n11. Advanced Features:")
        print("   ✓ Automatic feature engineering")
        print("   ✓ Text feature support")
        print("   ✓ Image feature support") 
        print("   ✓ Multi-modal learning")
        print("   ✓ Time series support")
        print("   ✓ Automatic data cleaning")
        print("   ✓ Memory management")
        
        # Model deployment
        print("\n12. Deployment Options:")
        print("   ✓ Model serialization")
        print("   ✓ AWS SageMaker integration")
        print("   ✓ Model artifacts export")
        print("   ✓ Inference optimization")
        
        # Clean up
        predictor.delete_models(models_to_keep='best', dry_run=False)
        
        print("\n" + "="*80)
        print("AUTOGLUON SUMMARY")
        print("="*80)
        print(f"✓ Models tested: {len(hyperparameters)}")
        print(f"✓ Total models trained: {model_info['num_models_trained']}")
        print("✓ Presets: 6 (including deployment optimization)")
        print("✓ Bayesian optimization: Yes")
        print("✓ Optuna support: No")
        print("✓ Multi-modal support: Yes")
        print("✓ Enterprise features: AWS integration")
        print("✓ GPU support: Yes (for neural networks)")
        print("✓ Production ready: Excellent")
        
    except ImportError as e:
        print(f"\nError: AutoGluon is not installed. Please install it using:")
        print("pip install autogluon")
        print(f"Error details: {e}")
    except Exception as e:
        print(f"\nError during AutoGluon experiment: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_autogluon_experiment()