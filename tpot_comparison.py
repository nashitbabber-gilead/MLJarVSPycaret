"""
TPOT (Tree-based Pipeline Optimization Tool) Comparison Script
TPOT - Genetic Programming based AutoML for pipeline optimization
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

def run_tpot_experiment():
    """Run TPOT AutoML experiment with genetic programming"""
    print("="*80)
    print("TPOT AUTOML EXPERIMENT (Genetic Programming)")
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
        from tpot import TPOTClassifier
        
        print("\n1. TPOT Unique Features:")
        print("   - Genetic Programming for pipeline optimization")
        print("   - Automatic pipeline construction")
        print("   - Feature engineering automation")
        print("   - Exports Python code for the best pipeline")
        print("   - Scikit-learn based")
        
        print("\n2. Available Algorithms in TPOT:")
        print("   Classifiers:")
        print("   - Random Forest")
        print("   - Extra Trees")
        print("   - Gradient Boosting")
        print("   - XGBoost")
        print("   - LightGBM (if installed)")
        print("   - Decision Trees")
        print("   - KNN")
        print("   - SVM")
        print("   - Logistic Regression")
        print("   - Naive Bayes")
        print("   - Neural Networks (MLPClassifier)")
        
        print("\n   Preprocessors:")
        print("   - PCA")
        print("   - Feature Selection")
        print("   - Polynomial Features")
        print("   - Normalizers")
        print("   - Scalers")
        
        print("\n3. Configuration Options:")
        configs = {
            'TPOT light': 'Fast subset of operators',
            'TPOT MDR': 'Multifactor dimensionality reduction',
            'TPOT sparse': 'Sparse data optimized',
            'TPOT NN': 'Neural network pipelines',
            'Default': 'All operators'
        }
        
        for config, desc in configs.items():
            print(f"   - {config}: {desc}")
        
        print("\n4. Running TPOT with Genetic Programming...")
        print("   Configuration:")
        print("   - Generations: 5")
        print("   - Population size: 50")
        print("   - Time limit: 5 minutes")
        print("   - CV folds: 5")
        
        start_time = time.time()
        
        # Initialize TPOT
        tpot = TPOTClassifier(
            generations=5,  # Number of iterations
            population_size=50,  # Number of pipelines per generation
            offspring_size=None,  # Jeff notes: uses population_size if None
            mutation_rate=0.9,
            crossover_rate=0.1,
            scoring='accuracy',
            cv=5,  # Cross-validation folds
            subsample=1.0,
            n_jobs=-1,
            max_time_mins=5,  # 5 minutes max
            max_eval_time_mins=1,  # Max time per pipeline
            random_state=42,
            config_dict='TPOT light',  # Use lighter config for speed
            template=None,
            warm_start=False,
            memory=None,
            use_dask=False,
            periodic_checkpoint_folder=None,
            early_stop=3,
            verbosity=2,
            disable_update_check=True
        )
        
        # Fit TPOT
        tpot.fit(X_train, y_train)
        train_time = time.time() - start_time
        print(f"\nTraining completed in {train_time:.2f} seconds")
        
        # Evaluate
        print("\n5. Model Evaluation:")
        y_pred = tpot.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"   Test Accuracy: {accuracy:.4f}")
        
        # Export the best pipeline
        print("\n6. Best Pipeline Export:")
        tpot.export('tpot_best_pipeline.py')
        print("   ✓ Pipeline exported to: tpot_best_pipeline.py")
        print("   ✓ Fully reproducible Python code")
        print("   ✓ No TPOT dependency needed for deployment")
        
        # Get pipeline details
        print("\n7. Best Pipeline Structure:")
        print(f"   Pipeline: {tpot.fitted_pipeline_}")
        
        # Genetic Programming details
        print("\n8. Genetic Programming Process:")
        print("   ✓ Population initialization")
        print("   ✓ Fitness evaluation (cross-validation)")
        print("   ✓ Selection (tournament)")
        print("   ✓ Crossover (pipeline mixing)")
        print("   ✓ Mutation (operator changes)")
        print("   ✓ Elitism (best pipeline preserved)")
        
        # Optimization methods
        print("\n9. Optimization Approach:")
        print("   ✓ Genetic Programming (primary)")
        print("   ✓ Evolutionary algorithms")
        print("   ✓ Multi-objective optimization (Pareto)")
        print("   ✗ No Bayesian optimization")
        print("   ✗ No Optuna integration")
        print("   ✗ No gradient-based optimization")
        
        # Pipeline components
        print("\n10. Pipeline Building Blocks:")
        print("   ✓ Feature preprocessing")
        print("   ✓ Feature selection")
        print("   ✓ Feature construction")
        print("   ✓ Model selection")
        print("   ✓ Ensemble methods")
        print("   ✓ Stacking capabilities")
        
        # Production features
        print("\n11. Production Features:")
        print("   ✓ Python code export")
        print("   ✓ Scikit-learn compatible")
        print("   ✓ Pickle serialization")
        print("   ✓ No external dependencies for deployment")
        print("   ✓ Reproducible pipelines")
        print("   ✓ Memory caching")
        
        # Advanced features
        print("\n12. Advanced Features:")
        print("   ✓ Custom operators")
        print("   ✓ Custom scoring functions")
        print("   ✓ Dask integration (distributed)")
        print("   ✓ Template pipelines")
        print("   ✓ Warm start from previous runs")
        print("   ✓ Periodic checkpointing")
        
        # Limitations
        print("\n13. Limitations:")
        print("   ⚠️ Can be slow for large datasets")
        print("   ⚠️ Limited deep learning support")
        print("   ⚠️ No native GPU acceleration")
        print("   ⚠️ Genetic programming can be unpredictable")
        
        # Best use cases
        print("\n14. Best Use Cases:")
        print("   ✓ Small to medium datasets")
        print("   ✓ When interpretable pipelines needed")
        print("   ✓ Feature engineering exploration")
        print("   ✓ Academic/research projects")
        print("   ✓ Baseline model creation")
        
        print("\n" + "="*80)
        print("TPOT SUMMARY")
        print("="*80)
        print(f"✓ Optimization: Genetic Programming")
        print(f"✓ Generations: 5")
        print(f"✓ Population size: 50")
        print(f"✓ Test accuracy: {accuracy:.4f}")
        print("✓ Pipeline export: Python code")
        print("✓ Scikit-learn based: Yes")
        print("✓ Tree models: XGBoost, LightGBM, RF, ET")
        print("✗ Optuna support: No")
        print("✗ Deep learning: Limited")
        print("✓ Best for: Pipeline exploration")
        
    except ImportError as e:
        print(f"\nError: TPOT is not installed. Please install it using:")
        print("pip install tpot")
        print("pip install tpot[dask]  # For distributed computing")
        print(f"Error details: {e}")
    except Exception as e:
        print(f"\nError during TPOT experiment: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_tpot_experiment()