# 🌍 UrbanScope: Smart Land Cover Classification System

An advanced machine learning web application for land cover classification using multiple ML algorithms with a stunning Neo Geo Intelligence Dashboard interface.

## ✨ Features

### 🧠 Machine Learning
- **4 ML Algorithms**: Decision Tree, Random Forest, KNN, SVM
- **Automatic Training Pipeline**: Data loading, preprocessing, training, evaluation
- **Model Comparison**: Side-by-side accuracy comparison
- **Best Model Selection**: Automatically identifies and saves the best performing model
- **Confusion Matrix**: Visual representation of model performance

### 🎯 Advanced Functionality
- **User Model Selection**: Choose which algorithm to use for predictions
- **Compare All Models**: See predictions from all 4 models simultaneously
- **Accuracy Dashboard**: Interactive bar chart visualization
- **Real-time Predictions**: Input features and get instant predictions
- **Best Model Recommendation**: System suggests the most accurate model

### 🎨 UI/UX (Neo Geo Intelligence Dashboard)
- **Glassmorphism Design**: Blur effects with transparency
- **Gradient Background**: Purple → Blue → Cyan gradient
- **Neon Highlights**: Cyan (#00f5d4) and Orange (#ff9f1c) accents
- **Smooth Animations**: Hover effects and transitions
- **Responsive Layout**: Works on all screen sizes
- **Interactive Charts**: Chart.js powered visualizations
- **Loading Animations**: Professional loading overlay

## 📁 Project Structure

```
UrbanScope/
├── app.py                          # Flask backend
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── dataset/
│   ├── generate_dataset.py        # Dataset generator
│   └── land_cover_data.csv        # Generated dataset
├── saved_models/
│   └── best_model.pkl             # Saved best model
├── templates/
│   └── index.html                 # Main HTML page
└── static/
    ├── css/
    │   └── style.css              # Styles
    └── js/
        └── script.js              # Frontend logic
```

## 🚀 Installation & Setup

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Generate Dataset
```bash
python dataset/generate_dataset.py
```

This creates a CSV file with 1000 samples across 5 land cover classes:
- Urban
- Forest
- Water
- Agriculture
- Barren

Features include: NDVI, NDWI, NIR, Red, Green, Blue, SWIR, Elevation, Slope

### Step 3: Run the Application
```bash
python app.py
```

### Step 4: Open Browser
Navigate to: `http://127.0.0.1:5000`

## 📊 How to Use

### 1. Train Models
- Click on "Train Models" in the sidebar
- Click "Start Training" button
- Wait for training to complete (loading animation will show)
- View accuracy results for all 4 models

### 2. Compare Models
- Navigate to "Compare Models"
- View accuracy comparison table
- Select a model to view its confusion matrix

### 3. Make Predictions
- Go to "Predict" section
- Select a model from dropdown (or use recommended model)
- Enter feature values (NDVI, NDWI, NIR, etc.)
- Click "Predict" to see the land cover classification

### 4. Advanced Predictions
- Navigate to "Advanced" section
- Enter feature values
- Click "Predict with All Models"
- See predictions from all 4 models side-by-side
- Best model is highlighted with 🏆

## 🎨 Color Palette

- **Background Gradient**: `#667eea → #764ba2 → #00d4ff`
- **Primary Accent**: `#00f5d4` (Cyan)
- **Secondary Accent**: `#ff9f1c` (Orange)
- **Text**: White with varying opacity
- **Glass Cards**: `rgba(255, 255, 255, 0.1)` with blur

## 🔧 Technical Details

### Backend (Flask)
- Automatic data preprocessing (handles missing values)
- Train-test split (80-20)
- Model training with scikit-learn
- Model persistence with pickle
- RESTful API endpoints

### Frontend
- Vanilla JavaScript (no frameworks)
- Chart.js for visualizations
- Font Awesome icons
- CSS animations and transitions
- Responsive grid layouts

### ML Pipeline
1. Load CSV dataset
2. Drop missing values
3. Split features and target
4. Train-test split
5. Train 4 models
6. Evaluate with accuracy and confusion matrix
7. Save best model

## 📈 API Endpoints

- `POST /train` - Train all models
- `POST /predict` - Make prediction with selected model
- `POST /predict_all` - Get predictions from all models
- `GET /confusion_matrix/<model_name>` - Get confusion matrix
- `GET /model_info` - Get model information

## 🎯 Dataset Features

- **NDVI**: Normalized Difference Vegetation Index
- **NDWI**: Normalized Difference Water Index
- **NIR**: Near Infrared reflectance
- **Red**: Red band reflectance
- **Green**: Green band reflectance
- **Blue**: Blue band reflectance
- **SWIR**: Short Wave Infrared reflectance
- **Elevation**: Terrain elevation
- **Slope**: Terrain slope

## 🏆 Models Implemented

1. **Decision Tree**: Fast, interpretable
2. **Random Forest**: Ensemble method, high accuracy
3. **KNN**: Instance-based learning
4. **SVM**: Support Vector Machine with RBF kernel

## 💡 Tips

- Train models first before making predictions
- Use the recommended model for best accuracy
- Compare all models to see prediction variations
- Check confusion matrix to understand model performance
- Refresh the page to reset the application

## 🎉 Enjoy UrbanScope!

Built with ❤️ using Flask, scikit-learn, and modern web technologies.
