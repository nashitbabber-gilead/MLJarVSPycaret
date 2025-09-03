# AutoML Framework Comparison for Production Use Cases

A comprehensive comparison of 7 leading open-source AutoML frameworks suitable for commercial use, with focus on production readiness, model support, and hyperparameter tuning capabilities.

## 🎯 Quick Results

### Top 3 for Production (Ranked):
1. **🥇 AutoGluon** (9.5/10) - Best overall with AWS support
2. **🥈 FLAML** (8.5/10) - Most cost-effective with Optuna support  
3. **🥉 H2O AutoML** (9/10) - Industry standard with distributed computing

### Best for Specific Needs:
- **Optuna Integration**: MLJAR AutoML (native support)
- **Cost-Effectiveness**: FLAML 
- **Enterprise**: AutoGluon or H2O
- **Code Export**: TPOT
- **Deep Learning**: AutoKeras

## 📁 Repository Contents

### Python Implementation Files
| File | Framework | Key Features |
|------|-----------|--------------|
| `pycaret_comparison.py` | PyCaret | Extensive model variety, MLflow integration |
| `mljar_comparison.py` | MLJAR AutoML | Native Optuna, production mode |
| `autogluon_comparison.py` | AutoGluon | Multi-modal, AWS integration, GPU support |
| `h2o_comparison.py` | H2O AutoML | Distributed computing, MOJO deployment |
| `flaml_comparison.py` | FLAML | Cost-effective, Microsoft-backed |
| `autokeras_comparison.py` | AutoKeras | Neural architecture search |
| `tpot_comparison.py` | TPOT | Genetic programming, code export |

### Reports & Analysis
| File | Description |
|------|-------------|
| `AutoML_Comparison_Report.md` | PyCaret vs MLJAR detailed comparison |
| `Complete_AutoML_Comparison.md` | Comprehensive comparison of all 7 frameworks |
| `AutoML_Comparison_Report.html` | Print-ready HTML version |
| `Complete_AutoML_Comparison.html` | Print-ready HTML version |

### Utilities
| File | Purpose |
|------|---------|
| `html_converter.py` | Convert markdown reports to print-ready HTML |
| `convert_md_to_pdf.py` | Advanced PDF conversion script |
| `simple_md_to_pdf.py` | Simple PDF conversion script |

## 🚀 Quick Start

### 1. Install Dependencies
```bash
# Install all AutoML frameworks
pip install pycaret mljar-supervised autogluon h2o flaml[optuna] autokeras tpot

# For PDF conversion (optional)
pip install markdown weasyprint
```

### 2. Run Comparisons
```bash
# Run individual framework tests
python pycaret_comparison.py
python mljar_comparison.py
python autogluon_comparison.py
python h2o_comparison.py
python flaml_comparison.py
python autokeras_comparison.py
python tpot_comparison.py

# Convert reports to HTML/PDF
python html_converter.py
```

## 📊 Comparison Matrix

### Tree-Based Model Support
| Framework | LightGBM | XGBoost | CatBoost | Random Forest | Extra Trees |
|-----------|----------|---------|----------|---------------|-------------|
| **AutoGluon** | ✅ | ✅ | ✅ | ✅ | ✅ |
| **H2O** | ⚠️ Via GBM | ✅ | ❌ | ✅ DRF | ❌ |
| **FLAML** | ✅ | ✅ | ✅ | ✅ | ✅ |
| **MLJAR** | ✅ | ✅ | ✅ | ✅ | ✅ |
| **PyCaret** | ✅ | ✅ | ✅ | ✅ | ✅ |
| **TPOT** | ✅ Optional | ✅ | ❌ | ✅ | ✅ |
| **AutoKeras** | ❌ | ❌ | ❌ | ❌ | ❌ |

### Hyperparameter Optimization
| Framework | Random Search | Bayesian Opt | Optuna (Native) | Cost-Aware | Multi-fidelity |
|-----------|---------------|--------------|-----------------|------------|----------------|
| **MLJAR** | ✅ | ✅ | ✅ **Best** | ❌ | ❌ |
| **FLAML** | ✅ | ✅ BlendSearch | ✅ Good | ✅ **Best** | ✅ |
| **AutoGluon** | ✅ | ✅ | ❌ | ⚠️ | ✅ |
| **H2O** | ✅ | ❌ | ❌ | ❌ | ❌ |
| **PyCaret** | ✅ | ✅ | ❌ | ❌ | ❌ |
| **TPOT** | ⚠️ GA-based | ❌ | ❌ | ⚠️ | ❌ |
| **AutoKeras** | ✅ | ✅ | ❌ | ❌ | ✅ Hyperband |

### Production Readiness Scores
| Framework | Score | Strengths | Weaknesses |
|-----------|-------|-----------|------------|
| **AutoGluon** | **9.5/10** | Multi-modal, AWS, GPU, distributed | Large dependencies |
| **H2O** | **9/10** | MOJO/POJO, distributed, enterprise | No Optuna, Java dependency |
| **FLAML** | **8.5/10** | Lightweight, cost-effective | Smaller community |
| **MLJAR** | **8/10** | Native Optuna, clean API | Less enterprise features |
| **PyCaret** | **7.5/10** | Many models, good docs | Complex API |
| **TPOT** | **6.5/10** | Code export, no dependencies | Slow, unpredictable |
| **AutoKeras** | **6/10** | Deep learning, TF ecosystem | No tree models |

## 🎯 Framework Selection Guide

### When to Use Each Framework

#### AutoGluon ✅
- Enterprise production deployments
- Multi-modal data (text, image, tabular)
- AWS ecosystem integration
- GPU-accelerated deep learning

#### FLAML ✅
- Cost-constrained environments
- Fastest training times needed
- Microsoft Azure integration
- Research/experimentation

#### H2O AutoML ✅
- Distributed computing requirements
- Java/JVM deployment environments
- Enterprise support needed
- Real-time scoring at scale

#### MLJAR AutoML ✅
- Optuna optimization critical
- Clean, simple API needed
- Rapid prototyping
- Small to medium datasets

#### PyCaret ✅
- Educational purposes
- Need variety of models
- MLflow integration required
- Traditional ML focus

#### TPOT ✅
- Need exportable pipeline code
- Academic/research projects
- Pipeline structure exploration
- Small datasets

#### AutoKeras ✅
- Deep learning focus only
- Neural architecture search needed
- TensorFlow deployment
- Large datasets with GPUs

## 📈 Key Findings

### For Production Use Cases:
1. **AutoGluon** provides the most comprehensive solution with enterprise backing
2. **FLAML** offers the best cost-effectiveness and speed
3. **MLJAR AutoML** has the best native Optuna integration
4. **H2O AutoML** excels in distributed computing scenarios

### For Optuna Support:
1. **MLJAR AutoML** - Native dedicated mode
2. **FLAML** - Good integration with BlendSearch
3. Others - No native support

### For Tree-Based Models:
- All frameworks except AutoKeras support the key models (LightGBM, XGBoost, Random Forest)
- **AutoGluon** has the most optimized implementations
- **FLAML** provides the most efficient hyperparameter tuning

## 🔄 Converting Reports to PDF

The repository includes HTML versions of all reports that can be easily converted to PDF:

1. Open any `.html` file in your web browser
2. Click the "🖨️ Print to PDF" button or press Ctrl/Cmd + P
3. Select "Save as PDF" in the print dialog
4. Choose your destination and save

## 📄 License

This project is open source and available under the MIT License. All compared frameworks have their respective open-source licenses suitable for commercial use.

## 🤝 Contributing

Feel free to contribute by:
- Adding new AutoML frameworks
- Updating benchmark results
- Improving documentation
- Reporting issues

## 📞 Contact

Created as part of an AutoML framework evaluation study. For questions or suggestions, please open an issue in this repository.

---

**Last Updated**: September 2025  
**Status**: Active Development  
**Frameworks Compared**: 7 (PyCaret, MLJAR, AutoGluon, H2O, FLAML, AutoKeras, TPOT)