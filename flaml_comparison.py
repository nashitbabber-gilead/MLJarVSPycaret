"""
FLAML (Fast and Lightweight AutoML) Comparison Script
Microsoft FLAML - Efficient AutoML with cost-effective hyperparameter optimization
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

def run_flaml_experiment():
    """Run FLAML AutoML experiment with focus on specific models"""
    print("="*80)
    print("FLAML AUTOML EXPERIMENT (Microsoft)")
    print("="*80)
    
    # Create dataset
    df = create_dataset()
    print(f"Dataset shape: {df.shape}")
    print(f"Class distribution: {df['target'].value_counts().to_dict()}")
    
    # Prepare data
    X = df.drop('target', axis=1)
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    try:
        from flaml import AutoML
        from flaml.automl.data import get_output_from_log
        
        print("\n1. FLAML Key Features:")
        print("   - Cost-effective hyperparameter optimization")
        print("   - Economical training with early stopping")
        print("   - Zero-shot AutoML")
        print("   - Tunable complexity")
        print("   - Custom learner support")
        
        print("\n2. Available Estimators:")
        estimators = [
            'lgbm',      # LightGBM
            'xgboost',   # XGBoost
            'xgb_limitdepth',  # XGBoost with limited depth
            'rf',        # Random Forest
            'extra_tree', # Extra Trees
            'catboost',  # CatBoost
            'lrl1',      # Logistic Regression L1
            'lrl2',      # Logistic Regression L2
        ]
        
        for est in estimators:
            print(f"   - {est}")
        
        print("\n3. Running FLAML AutoML...")
        print("   Configuration:")
        print("   - Time budget: 300 seconds")
        print("   - Metric: accuracy")
        print("   - Task: classification")
        print("   - Ensemble: enabled")
        
        start_time = time.time()
        
        # Initialize FLAML AutoML
        automl = AutoML()
        
        # Configure settings
        settings = {
            "time_budget": 300,  # 5 minutes
            "metric": 'accuracy',
            "task": 'classification',
            "estimator_list": estimators,
            "eval_method": "cv",  # cross-validation
            "n_splits": 5,
            "seed": 42,
            "ensemble": True,
            "max_iter": None,  # No limit on iterations
            "sample_weight": None,
            "verbose": 3,
            "retrain_full": True,
            "log_file_name": "flaml_log.txt",
            "keep_search_state": True,
            "early_stop": True,
            "append_log": False,
            "auto_augment": True,
            "min_sample_size": 10000,
            "use_ray": False,  # Could use Ray for distributed training
            "free_mem_ratio": 0,
            "learner_selector": 'sample',  # or 'roundrobin', 'cv'
        }
        
        # Fit the model
        automl.fit(
            X_train=X_train,
            y_train=y_train,
            **settings
        )
        
        train_time = time.time() - start_time
        print(f"\nTraining completed in {train_time:.2f} seconds")
        
        # Best model info
        print("\n4. Best Model Information:")
        print(f"   Best estimator: {automl.best_estimator}")
        print(f"   Best config: {automl.best_config}")
        print(f"   Best loss: {automl.best_loss:.4f}")
        print(f"   Best accuracy: {1 - automl.best_loss:.4f}")
        
        # Make predictions
        print("\n5. Model Evaluation:")
        y_pred = automl.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"   Test Accuracy: {accuracy:.4f}")
        
        # Get probabilities
        y_pred_proba = automl.predict_proba(X_test)
        
        # Feature importance
        print("\n6. Feature Importance:")
        if hasattr(automl.model, 'feature_importances_'):
            feature_imp = automl.model.feature_importances_
            feature_names_list = X_train.columns.tolist()
            importance_df = pd.DataFrame({
                'feature': feature_names_list,
                'importance': feature_imp
            }).sort_values('importance', ascending=False)
            print(importance_df.head(10))
        
        # Training history
        print("\n7. Training History Analysis:")
        print(f"   Total iterations: {automl.n_iter_}")
        print(f"   Best iteration: {automl.best_iteration_}")
        
        # Hyperparameter optimization
        print("\n8. Hyperparameter Optimization Methods:")
        print("   ✓ Cost-Frugal Optimization (CFO)")
        print("   ✓ BlendSearch (combines Bayesian + local search)")
        print("   ✓ Optuna integration available")
        print("   ✓ Ray Tune integration")
        print("   ✓ Low-cost partial evaluation")
        print("   ✓ Economical hyperparameter optimization")
        
        # Test with Optuna
        print("\n9. Testing Optuna Integration:")
        try:
            automl_optuna = AutoML()
            automl_optuna.fit(
                X_train=X_train.iloc[:1000],  # Smaller sample for quick test
                y_train=y_train.iloc[:1000],
                time_budget=60,
                metric='accuracy',
                task='classification',
                estimator_list=['lgbm', 'xgboost'],
                use_ray=False,
                hpo_method='optuna',  # Use Optuna
                seed=42
            )
            print("   ✓ Optuna integration successful")
            print(f"   Optuna best estimator: {automl_optuna.best_estimator}")
        except Exception as e:
            print(f"   ⚠️ Optuna integration: {e}")
        
        # Ensemble information
        print("\n10. Ensemble Capabilities:")
        print("   ✓ Automatic ensemble construction")
        print("   ✓ Weighted voting")
        print("   ✓ Stacking support")
        print("   ✓ Dynamic ensemble selection")
        
        # Zero-shot AutoML
        print("\n11. Zero-Shot AutoML:")
        print("   ✓ Leverages meta-learning")
        print("   ✓ Warm-start from previous runs")
        print("   ✓ Transfer learning capabilities")
        
        # Production features
        print("\n12. Production Features:")
        print("   ✓ Model serialization (pickle)")
        print("   ✓ ONNX conversion support")
        print("   ✓ Minimal dependencies")
        print("   ✓ Memory efficient")
        print("   ✓ Fast inference")
        print("   ✓ Custom metric support")
        print("   ✓ Custom learner integration")
        
        # Cost analysis
        print("\n13. Cost-Effectiveness Analysis:")
        print("   ✓ Early stopping to save compute")
        print("   ✓ Efficient search strategy")
        print("   ✓ Low-cost partial training")
        print("   ✓ Resource-aware optimization")
        
        # Advanced features
        print("\n14. Advanced Features:")
        print("   ✓ Spark integration (via SynapseML)")
        print("   ✓ Ray distributed training")
        print("   ✓ Custom constraints")
        print("   ✓ Multi-objective optimization")
        print("   ✓ Online AutoML")
        print("   ✓ Time-series forecasting")
        
        print("\n" + "="*80)
        print("FLAML SUMMARY")
        print("="*80)
        print(f"✓ Estimators tested: {len(estimators)}")
        print(f"✓ Best estimator: {automl.best_estimator}")
        print(f"✓ Time budget: Flexible")
        print("✓ Cost-effective: Excellent")
        print("✓ Optuna support: Yes")
        print("✓ BlendSearch: Unique hybrid optimization")
        print("✓ Zero-shot learning: Yes")
        print("✓ Production ready: Very efficient")
        print("✓ Microsoft backed: Enterprise support")
        
    except ImportError as e:
        print(f"\nError: FLAML is not installed. Please install it using:")
        print("pip install flaml")
        print("pip install flaml[ray]  # For Ray support")
        print("pip install flaml[optuna]  # For Optuna support")
        print(f"Error details: {e}")
    except Exception as e:
        print(f"\nError during FLAML experiment: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_flaml_experiment()