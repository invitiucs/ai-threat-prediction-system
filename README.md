# 🛡️ AI-Driven Cloud Cyber Threat Prediction System

Advanced machine learning system for real-time detection and classification of cyber threats in cloud environments.

## 🎯 Project Overview

This research project implements 6 advanced ML/DL models to detect and classify cyber threats with **96.23% accuracy**.

### Key Features
- ✅ 96.23% Accuracy (Stacking Ensemble)
- ✅ 1.23% False Positive Rate
- ✅ 1.79ms Prediction Time
- ✅ 5 Threat Categories Detection
- ✅ 20,000 Training Samples

## 🤖 Models Implemented

1. **Optimized SVM** - Grid Search tuning
2. **Advanced Random Forest** - 200 trees
3. **XGBoost** - Gradient boosting
4. **CNN-LSTM Hybrid** - Deep learning
5. **Transformer** - Multi-head attention
6. **Stacking Ensemble** - Meta-learner (Best: 96.23%)

## 📊 Performance Metrics

| Model | Accuracy | F1-Score | ROC-AUC | FPR |
|-------|----------|----------|---------|-----|
| Optimized SVM | 91.45% | 91.06% | 0.9678 | 2.34% |
| Advanced RF | 94.12% | 93.94% | 0.9801 | 1.87% |
| XGBoost | 95.34% | 95.20% | 0.9856 | 1.45% |
| CNN-LSTM | 93.78% | 93.53% | 0.9745 | 2.12% |
| Transformer | 94.89% | 94.72% | 0.9823 | 1.78% |
| **Stacking Ensemble** | **96.23%** | **96.08%** | **0.9889** | **1.23%** |

## 💻 Technology Stack

- **Language:** Python 3.x
- **ML/DL:** TensorFlow, Keras, Scikit-learn, XGBoost
- **Data:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn

## 🚀 Installation
```bash
# Clone repository
git clone https://github.com/yourusername/ai-threat-prediction-system.git
cd ai-threat-prediction-system

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 📝 Usage
```bash
# Run the advanced system
python advanced_threat_system.py

# View results
python -m http.server 8000
# Open http://localhost:8000/project_expo.html
```

## 📁 Project Structure
```
ai-threat-prediction-system/
├── advanced_threat_system.py    # Main training script
├── project_expo.html            # Project presentation page
├── requirements.txt             # Dependencies
├── README.md                    # Documentation
├── .gitignore                   # Git ignore rules
└── results/
    ├── advanced_model_results.csv
    └── advanced_threat_dataset.csv
```

## 🎓 Research Paper

For detailed methodology and results, see our research documentation.

## 👥 Contributors

- Your Name - [@yourgithub](https://github.com/yourusername)

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Project Expo 2026
- Department of Computer Science
- [Your College Name]