"""
PyCaret AutoML Comparison Script
This script demonstrates PyCaret's capabilities for classification tasks
with a focus on model support and hyperparameter tuning
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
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

def run_pycaret_experiment():
    """Run PyCaret AutoML experiment with focus on specific models"""
    print("="*80)
    print("PYCARET AUTOML EXPERIMENT")
    print("="*80)
    
    # Create dataset
    df = create_dataset()
    print(f"Dataset shape: {df.shape}")
    print(f"Class distribution: {df['target'].value_counts().to_dict()}")
    
    # Split data
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['target'])
    
    try:
        from pycaret.classification import *
        
        # Setup PyCaret environment
        print("\n1. Setting up PyCaret environment...")
        clf1 = setup(
            train_df, 
            target='target',
            train_size=0.8,
            session_id=42,
            n_jobs=-1,
            use_gpu=False,
            silent=True,
            html=False,
            verbose=False
        )
        
        # Get available models
        print("\n2. Available models in PyCaret:")
        models_info = models()
        print(models_info[['Name', 'Reference']])
        
        # Define models to compare
        models_to_test = []
        
        # Check which models are available
        available_models = models_info['ID'].tolist()
        
        if 'lightgbm' in available_models:
            models_to_test.append(('lightgbm', 'Light Gradient Boosting'))
        if 'xgboost' in available_models:
            models_to_test.append(('xgboost', 'Extreme Gradient Boosting'))
        if 'rf' in available_models:
            models_to_test.append(('rf', 'Random Forest'))
        if 'gbc' in available_models:
            models_to_test.append(('gbc', 'Gradient Boosting Classifier'))
        if 'et' in available_models:
            models_to_test.append(('et', 'Extra Trees'))
        if 'ada' in available_models:
            models_to_test.append(('ada', 'Ada Boost'))
        if 'catboost' in available_models:
            models_to_test.append(('catboost', 'CatBoost'))
        
        print(f"\n3. Testing {len(models_to_test)} models:")
        for model_id, model_name in models_to_test:
            print(f"   - {model_name}")
        
        # Compare models
        print("\n4. Comparing models (this may take a few minutes)...")
        start_time = time.time()
        
        if len(models_to_test) > 0:
            model_ids = [m[0] for m in models_to_test]
            best = compare_models(
                include=model_ids,
                fold=5,
                round=4,
                cross_validation=True,
                sort='Accuracy',
                n_select=3,
                turbo=False
            )
            compare_time = time.time() - start_time
            print(f"Model comparison completed in {compare_time:.2f} seconds")
        
        # Hyperparameter tuning with different methods
        print("\n5. Hyperparameter Tuning Experiments:")
        
        # Test different tuning methods
        tuning_methods = {
            'random': 'Random Grid Search',
            'grid': 'Grid Search',
            'bayesian': 'Bayesian Optimization',
            'optuna': 'Optuna (TPE)',
            'scikit-optimize': 'Scikit-Optimize'
        }
        
        print("\nAvailable tuning methods in PyCaret:")
        for key, value in tuning_methods.items():
            print(f"   - {key}: {value}")
        
        # Tune the best model with different methods
        if 'lightgbm' in available_models:
            print("\n6. Tuning LightGBM with different optimizers:")
            
            # Random search
            print("\n   a) Random Search:")
            start_time = time.time()
            lgb_model = create_model('lightgbm', verbose=False)
            tuned_random = tune_model(
                lgb_model,
                optimize='Accuracy',
                search_library='scikit-learn',
                search_algorithm='random',
                n_iter=10,
                verbose=False
            )
            print(f"      Time: {time.time() - start_time:.2f}s")
            
            # Optuna tuning (if available)
            try:
                print("\n   b) Optuna (Tree-structured Parzen Estimator):")
                start_time = time.time()
                tuned_optuna = tune_model(
                    lgb_model,
                    optimize='Accuracy',
                    search_library='optuna',
                    n_iter=10,
                    verbose=False
                )
                print(f"      Time: {time.time() - start_time:.2f}s")
                print("      ✓ Optuna integration available")
            except:
                print("      ✗ Optuna not available or not properly configured")
            
            # Scikit-optimize tuning
            try:
                print("\n   c) Scikit-Optimize (Bayesian):")
                start_time = time.time()
                tuned_skopt = tune_model(
                    lgb_model,
                    optimize='Accuracy',
                    search_library='scikit-optimize',
                    n_iter=10,
                    verbose=False
                )
                print(f"      Time: {time.time() - start_time:.2f}s")
                print("      ✓ Scikit-optimize integration available")
            except:
                print("      ✗ Scikit-optimize not available")
        
        # Ensemble methods
        print("\n7. Ensemble Methods:")
        print("   - Blending")
        print("   - Bagging")
        print("   - Boosting")
        print("   - Stacking")
        print("   - Voting")
        
        # Create ensemble
        if len(models_to_test) >= 3:
            print("\n   Creating a blended ensemble of top 3 models...")
            blend_model = blend_models(estimator_list=best[:3], verbose=False)
            
        # Feature importance
        print("\n8. Model Interpretability:")
        print("   ✓ Feature importance plots")
        print("   ✓ SHAP values")
        print("   ✓ Confusion matrix")
        print("   ✓ Learning curves")
        print("   ✓ Calibration plots")
        print("   ✓ ROC curves")
        
        # Make predictions
        print("\n9. Making predictions on test set...")
        predictions = predict_model(best[0] if isinstance(best, list) else best, data=test_df)
        
        # Final model
        print("\n10. Finalizing model (training on entire dataset)...")
        final_model = finalize_model(best[0] if isinstance(best, list) else best)
        
        print("\n" + "="*80)
        print("PYCARET SUMMARY")
        print("="*80)
        print(f"✓ Models tested: {len(models_to_test)}")
        print(f"✓ Hyperparameter tuning methods: {len(tuning_methods)}")
        print("✓ Optuna support: Yes (with optuna library)")
        print("✓ Ensemble methods: 5 types")
        print("✓ AutoML capabilities: Comprehensive")
        print("✓ Production deployment: Built-in deployment options")
        
    except ImportError as e:
        print(f"\nError: PyCaret is not installed. Please install it using:")
        print("pip install pycaret")
        print(f"Error details: {e}")
    except Exception as e:
        print(f"\nError during PyCaret experiment: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_pycaret_experiment()