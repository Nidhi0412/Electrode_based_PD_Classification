import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, classification_report, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# --- CONFIGURATION ---
BASE_PATH = '/home/nidhi/Langchain_tutorials/Practice/GenAI_APP/My_Project'
TEST_DIR = os.path.join(BASE_PATH, 'Classifications_data/Electrode_classifier/Test')
OUTPUT_DIR = os.path.join(BASE_PATH, 'outputs/Electrode_Analysis')
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_NAMES = ['Flat_type', 'Pointed_type']
POSITIVE_CLASS = 'Pointed_type'
POSITIVE_IDX = 1  # 0=Flat, 1=Pointed

# Define model paths (timestamps may need updating)
MODELS_CONFIG = {
    'VGG16': {
        'path': os.path.join(BASE_PATH, 'models/Electrode_Final_Models/Electrode_VGG16_Fixed_20251226_151734'),
        'folds': [1, 2, 3, 4, 5]
    },
    'ResNet50': {
        'path': os.path.join(BASE_PATH, 'models/Electrode_Final_Models/Electrode_ResNet50_Fixed_PENDING'), # Update this later
        'folds': [1, 2, 3, 4, 5]
    }
}

# --- IEEE PLOTTING DEFAULTS ---
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['xtick.major.width'] = 1.5
plt.rcParams['ytick.major.width'] = 1.5

def save_plot(fig, base_filename):
    """Save plot in png, jpg, and tiff formats with high DPI."""
    for ext in ['png', 'jpg', 'tiff']:
        fig.savefig(f"{base_filename}.{ext}", dpi=300, bbox_inches='tight')

def build_vgg16_architecture():
    base_model = VGG16(weights=None, include_top=False, input_shape=(224, 224, 3))
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    predictions = Dense(1, activation='sigmoid')(x)
    model = Model(inputs=base_model.input, outputs=predictions)
    return model

def build_resnet50_architecture():
    from tensorflow.keras.applications import ResNet50
    base_model = ResNet50(weights=None, include_top=False, input_shape=(224, 224, 3))
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    predictions = Dense(1, activation='sigmoid')(x)
    model = Model(inputs=base_model.input, outputs=predictions)
    return model

def get_test_generator():
    datagen = ImageDataGenerator(rescale=1./255)
    generator = datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=False
    )
    return generator

def evaluate_fold(model_name, fold, fold_dir):
    print(f"\n--- Evaluating {model_name} Fold {fold} ---")
    
    weights_path = os.path.join(fold_dir, 'best_weights.h5')
    
    if not os.path.exists(weights_path):
        print(f"Skipping Fold {fold}: {weights_path} not found.")
        return None

    # Build model (Factory pattern)
    if model_name == 'VGG16':
        model = build_vgg16_architecture()
    elif model_name == 'ResNet50':
        model = build_resnet50_architecture()
    else:
        print(f"Unknown model: {model_name}")
        return None

    try:
        model.load_weights(weights_path)
    except Exception as e:
        print(f"Error loading weights for Fold {fold}: {e}")
        return None

    # Get Test Data
    test_gen = get_test_generator()
    y_true = test_gen.classes
    filenames = test_gen.filenames
    
    # Predict
    preds = model.predict(test_gen, verbose=0)
    y_prob = preds.ravel()
    y_pred = (y_prob > 0.5).astype(int)
    
    # Calculate Metrics
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    metrics = {
        'model': model_name,
        'fold': fold,
        'auc': float(roc_auc),
        'accuracy': float(acc),
        'precision': float(prec),
        'recall': float(rec),
        'f1': float(f1)
    }
    
    # Save artifacts specific to this model
    fold_output_dir = os.path.join(OUTPUT_DIR, model_name, f'fold_{fold}')
    os.makedirs(fold_output_dir, exist_ok=True)
    
    np.save(os.path.join(fold_output_dir, 'y_true.npy'), y_true)
    np.save(os.path.join(fold_output_dir, 'y_prob.npy'), y_prob)
    
    return y_true, y_prob, metrics

def run_evaluation():
    print("=== STARTING ELECTRODE CLASSIFIER EVALUATION ===")
    
    summary_metrics = []
    pooled_results = {}
    
    for model_name, config in MODELS_CONFIG.items():
        if 'PENDING' in config['path']:
            print(f"Skipping {model_name} (Training Pending)")
            continue
            
        print(f"\nProcessing Model: {model_name}")
        all_y_true = []
        all_y_prob = []
        
        for fold in config['folds']:
            fold_dir = os.path.join(config['path'], f'fold_{fold}')
            result = evaluate_fold(model_name, fold, fold_dir)
            
            if result:
                y_true, y_prob, metrics = result
                all_y_true.append(y_true)
                all_y_prob.append(y_prob)
                summary_metrics.append(metrics)
        
        if all_y_true:
            pooled_y_true = np.concatenate(all_y_true)
            pooled_y_prob = np.concatenate(all_y_prob)
            pooled_results[model_name] = {'y_true': pooled_y_true, 'y_prob': pooled_y_prob}

    # Save Comparison Metrics
    if summary_metrics:
        pd.DataFrame(summary_metrics).to_csv(os.path.join(OUTPUT_DIR, 'comparison_metrics.csv'), index=False)

    # Comparison Plot
    if pooled_results:
        print("\nGenerating Comparison Plots...")
        fig, ax = plt.subplots(figsize=(10, 10))
        colors = {'VGG16': 'blue', 'ResNet50': 'red'}
        
        for model_name, data in pooled_results.items():
            fpr, tpr, _ = roc_curve(data['y_true'], data['y_prob'])
            roc_auc = auc(fpr, tpr)
            color = colors.get(model_name, 'green')
            ax.plot(fpr, tpr, color=color, lw=3, label=f'{model_name} (AUC = {roc_auc:.4f})')
        
        ax.plot([0, 1], [0, 1], color='grey', lw=2, linestyle='--')
        ax.set_xlabel('False Positive Rate', fontsize=16, fontweight='bold')
        ax.set_ylabel('True Positive Rate', fontsize=16, fontweight='bold')
        ax.set_title('ELECTRODE CLASSIFIER - MODEL COMPARISON', fontsize=18, fontweight='bold', pad=20)
        ax.legend(loc="lower right", fontsize=14)
        save_plot(fig, os.path.join(OUTPUT_DIR, 'roc_comparison'))
        plt.close(fig)
        
    print(f"\nEvaluation Complete! Results saved to: {OUTPUT_DIR}")

if __name__ == '__main__':
    run_evaluation()
