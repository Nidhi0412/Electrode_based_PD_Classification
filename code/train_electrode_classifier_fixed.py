"""
Electrode Classifier Training Script (Fixed Version)
====================================================
This script fixes the data leakage issue in the original electrode classifier by:
1. Implementing proper k-fold cross-validation at the image file level
2. Using minimal augmentation that preserves temporal features
3. Reducing regularization for better learning of subtle features

Author: Nidhi Singh
Institution: SVNIT Surat, Department of Electrical Engineering
Date: December 26, 2025
"""

from keras.applications import VGG16, ResNet50
from keras.models import Model
from keras.layers import Dense, GlobalAveragePooling2D, Dropout
from keras.optimizers import Adam
from keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import StratifiedKFold
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from datetime import datetime
import os
import argparse
import json
from glob import glob

def get_minimal_augmentation():
    """
    Minimal augmentation for electrode classification that preserves temporal features.
    Only brightness variation and minimal noise - NO phase shifts, rotations, or time masking.
    """
    augmentations = tf.keras.Sequential([
        tf.keras.layers.RandomBrightness(0.05),  # ±5% brightness for sensor gain variation
    ])
    
    class MinimalGaussianNoise(tf.keras.layers.Layer):
        def __init__(self, stddev=0.03, **kwargs):
            super().__init__(**kwargs)
            self.stddev = stddev
        
        def call(self, inputs, training=None):
            if not training:
                return inputs
            noise = tf.random.normal(shape=tf.shape(inputs), mean=0.0, stddev=self.stddev)
            return inputs + noise
    
    # Create the full augmentation model
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = augmentations(inputs)
    x = MinimalGaussianNoise(stddev=0.03)(x)
    
    return tf.keras.Model(inputs, x, name='minimal_electrode_augmentation')

def create_dataset_from_file_list(file_paths, labels, batch_size, augment=False, augmentation_model=None):
    """
    Create a TensorFlow dataset from a list of file paths and labels.
    
    Args:
        file_paths: List of image file paths
        labels: List of corresponding labels (0 or 1 for binary classification)
        batch_size: Batch size for training
        augment: Whether to apply augmentation
        augmentation_model: Augmentation model to use (if augment=True)
    
    Returns:
        tf.data.Dataset
    """
    def load_and_preprocess_image(path, label):
        # Read and decode image
        image = tf.io.read_file(path)
        image = tf.image.decode_png(image, channels=3)
        image = tf.image.resize(image, [224, 224])
        image = tf.cast(image, tf.float32) / 255.0
        return image, label
    
    # Create dataset
    dataset = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    dataset = dataset.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Shuffle (if training)
    if augment:
        dataset = dataset.shuffle(buffer_size=1000, reshuffle_each_iteration=True)
    
    # Batch the dataset
    dataset = dataset.batch(batch_size)
    
    # Apply augmentation to the BATCH (more efficient and fixes shape issue)
    if augment and augmentation_model is not None:
        def apply_augmentation(images, labels):
            images = augmentation_model(images, training=True)
            return images, labels
        dataset = dataset.map(apply_augmentation, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Prefetch
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset

def create_vgg16_model(params):
    """
    Create VGG16 model for binary electrode classification.
    Uses reduced regularization compared to the original script.
    """
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Fine-tune only the last 10 layers (reduced from 15)
    # Fine-tune only the last N layers
    unfreeze_count = params.get('unfreeze_layers', 10)
    for layer in base_model.layers[:-unfreeze_count]:
        layer.trainable = False
    for layer in base_model.layers[-unfreeze_count:]:
        layer.trainable = True
    
    # Build classification head with reduced regularization
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(params['dropout_rate'])(x)  # 0.3 instead of 0.5
    predictions = Dense(1, activation='sigmoid',
                       kernel_regularizer=tf.keras.regularizers.l2(params['l2_reg']))(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # Compile with gradient clipping
    optimizer = Adam(
        learning_rate=params['learning_rate'],
        clipnorm=1.0
    )
    
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def create_resnet50_model(params):
    """
    Create ResNet50 model for binary electrode classification.
    """
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Fine-tune only the last N layers
    unfreeze_count = params.get('unfreeze_layers', 10)
    for layer in base_model.layers[:-unfreeze_count]:
        layer.trainable = False
    for layer in base_model.layers[-unfreeze_count:]:
        layer.trainable = True
    
    # Build classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(params['dropout_rate'])(x)
    predictions = Dense(1, activation='sigmoid',
                       kernel_regularizer=tf.keras.regularizers.l2(params['l2_reg']))(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # Compile
    optimizer = Adam(
        learning_rate=params['learning_rate'],
        clipnorm=1.0
    )
    
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def get_callbacks(fold_dir, params):
    """Create training callbacks."""
    return [
        ModelCheckpoint(
            filepath=os.path.join(fold_dir, 'best_weights.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=params['early_stopping_patience'],
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.1,
            patience=params['lr_reduce_patience'],
            min_lr=1e-7,
            verbose=1
        ),
        CSVLogger(
            os.path.join(fold_dir, 'training_log.csv'),
            append=False
        )
    ]

def plot_learning_curves(history, fold_num, output_dir):
    """Plot and save learning curves for a single fold."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    ax1.set_title(f'Fold {fold_num} - Model Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Training Loss', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    ax2.set_title(f'Fold {fold_num} - Model Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'fold_{fold_num}_learning_curves.png'), dpi=150)
    plt.close()

def plot_confusion_matrix(y_true, y_pred, class_names, fold_num, output_dir):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title(f'Fold {fold_num} - Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'fold_{fold_num}_confusion_matrix.png'), dpi=150)
    plt.close()
    
    return cm

def train_with_proper_kfold(data_dir, params, output_dir, n_splits=5):
    """
    Train VGG16 or ResNet50 with PROPER k-fold cross-validation (no data leakage).
    
    Key difference from original: We split at the FILE level, not using validation_split.
    This ensures that no image appears in both train and validation sets.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = params.get('model_type', 'VGG16')
    experiment_name = f"Electrode_{model_type}_Fixed_{timestamp}"
    experiment_dir = os.path.join(output_dir, experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)
    
    # Load file paths and labels
    print("\n=== Loading Dataset ===")
    train_dir = os.path.join(data_dir, 'Train')
    
    flat_files = sorted(glob(os.path.join(train_dir, 'Flat_type', '*.png')))
    pointed_files = sorted(glob(os.path.join(train_dir, 'Pointed_type', '*.png')))
    
    print(f"Flat electrode samples: {len(flat_files)}")
    print(f"Pointed electrode samples: {len(pointed_files)}")
    
    # Create file paths and labels arrays
    all_files = np.array(flat_files + pointed_files)
    all_labels = np.array([0] * len(flat_files) + [1] * len(pointed_files))
    
    # Initialize cross-validation
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # Initialize augmentation model
    augmentation_model = get_minimal_augmentation()
    
    # Track metrics across folds
    fold_metrics = {
        'train_acc': [],
        'val_acc': [],
        'train_loss': [],
        'val_loss': []
    }
    
    # Train each fold
    for fold_num, (train_idx, val_idx) in enumerate(skf.split(all_files, all_labels), 1):
        if params.get('max_folds') and fold_num > params['max_folds']:
            print(f"Stopping after {params['max_folds']} folds as requested.")
            break
            
        print(f"\n{'='*60}")
        print(f"TRAINING FOLD {fold_num}/{n_splits}")
        print(f"{'='*60}")
        
        # Split data
        train_files = all_files[train_idx]
        train_labels = all_labels[train_idx]
        val_files = all_files[val_idx]
        val_labels = all_labels[val_idx]
        
        print(f"Training samples: {len(train_files)} (Flat: {np.sum(train_labels==0)}, Pointed: {np.sum(train_labels==1)})")
        print(f"Validation samples: {len(val_files)} (Flat: {np.sum(val_labels==0)}, Pointed: {np.sum(val_labels==1)})")
        
        # CRITICAL: Verify no overlap
        train_set = set(train_files)
        val_set = set(val_files)
        overlap = train_set.intersection(val_set)
        if overlap:
            raise ValueError(f"DATA LEAKAGE DETECTED! {len(overlap)} files appear in both train and val sets!")
        print("✓ No data leakage detected - train and validation sets are disjoint")
        
        # Create datasets
        train_dataset = create_dataset_from_file_list(
            train_files, train_labels, 
            params['batch_size'], 
            augment=True,  # Apply augmentation to training set
            augmentation_model=augmentation_model
        )
        
        val_dataset = create_dataset_from_file_list(
            val_files, val_labels, 
            params['batch_size'], 
            augment=False,  # NO augmentation on validation set
            augmentation_model=None
        )
        
        # Create model
        if params.get('model_type') == 'ResNet50':
            model = create_resnet50_model(params)
        else:
            model = create_vgg16_model(params)
        
        # Create fold directory
        fold_dir = os.path.join(experiment_dir, f'fold_{fold_num}')
        os.makedirs(fold_dir, exist_ok=True)
        
        # Get callbacks
        callbacks = get_callbacks(fold_dir, params)
        
        # Train model
        print(f"\nTraining fold {fold_num}...")
        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=params['epochs'],
            callbacks=callbacks,
            verbose=1
        )
        
        # Save model - SKIPPED to save disk space (best_weights.h5 is sufficient)
        # model.save(os.path.join(fold_dir, 'model.h5'))
        
        # Plot learning curves
        plot_learning_curves(history, fold_num, fold_dir)
        
        # Evaluate on validation set
        print(f"\nEvaluating fold {fold_num}...")
        y_true = []
        y_pred = []
        
        for images, labels in val_dataset:
            predictions = model.predict(images, verbose=0)
            y_pred.extend((predictions > 0.5).astype(int).flatten())
            y_true.extend(labels.numpy().astype(int))
        
        # Plot confusion matrix
        cm = plot_confusion_matrix(
            y_true, y_pred, 
            ['Flat_type', 'Pointed_type'], 
            fold_num, 
            fold_dir
        )
        
        # Generate classification report
        report = classification_report(
            y_true, y_pred,
            target_names=['Flat_type', 'Pointed_type'],
            digits=4
        )
        
        print(f"\nFold {fold_num} Classification Report:")
        print(report)
        
        # Save classification report
        with open(os.path.join(fold_dir, 'classification_report.txt'), 'w') as f:
            f.write(report)
        
        # Store final metrics
        final_train_acc = history.history['accuracy'][-1]
        final_val_acc = history.history['val_accuracy'][-1]
        final_train_loss = history.history['loss'][-1]
        final_val_loss = history.history['val_loss'][-1]
        
        fold_metrics['train_acc'].append(final_train_acc)
        fold_metrics['val_acc'].append(final_val_acc)
        fold_metrics['train_loss'].append(final_train_loss)
        fold_metrics['val_loss'].append(final_val_loss)
        
        print(f"\nFold {fold_num} Final Metrics:")
        print(f"  Train Accuracy: {final_train_acc:.4f}")
        print(f"  Val Accuracy: {final_val_acc:.4f}")
        print(f"  Train Loss: {final_train_loss:.4f}")
        print(f"  Val Loss: {final_val_loss:.4f}")
        print(f"  Train-Val Gap: {(final_train_acc - final_val_acc)*100:.2f}%")
        
        # Clear session
        tf.keras.backend.clear_session()
    
    # Calculate and save summary statistics
    print(f"\n{'='*60}")
    print("CROSS-VALIDATION SUMMARY")
    print(f"{'='*60}")
    
    summary = {
        'experiment_name': experiment_name,
        'timestamp': timestamp,
        'n_folds': n_splits,
        'metrics': {
            'train_accuracy': {
                'mean': float(np.mean(fold_metrics['train_acc'])),
                'std': float(np.std(fold_metrics['train_acc'])),
                'values': [float(x) for x in fold_metrics['train_acc']]
            },
            'val_accuracy': {
                'mean': float(np.mean(fold_metrics['val_acc'])),
                'std': float(np.std(fold_metrics['val_acc'])),
                'values': [float(x) for x in fold_metrics['val_acc']]
            },
            'train_loss': {
                'mean': float(np.mean(fold_metrics['train_loss'])),
                'std': float(np.std(fold_metrics['train_loss'])),
                'values': [float(x) for x in fold_metrics['train_loss']]
            },
            'val_loss': {
                'mean': float(np.mean(fold_metrics['val_loss'])),
                'std': float(np.std(fold_metrics['val_loss'])),
                'values': [float(x) for x in fold_metrics['val_loss']]
            }
        },
        'parameters': params
    }
    
    # Print summary
    print(f"Train Accuracy: {summary['metrics']['train_accuracy']['mean']:.4f} ± {summary['metrics']['train_accuracy']['std']:.4f}")
    print(f"Val Accuracy: {summary['metrics']['val_accuracy']['mean']:.4f} ± {summary['metrics']['val_accuracy']['std']:.4f}")
    print(f"Train Loss: {summary['metrics']['train_loss']['mean']:.4f} ± {summary['metrics']['train_loss']['std']:.4f}")
    print(f"Val Loss: {summary['metrics']['val_loss']['mean']:.4f} ± {summary['metrics']['val_loss']['std']:.4f}")
    
    avg_gap = summary['metrics']['train_accuracy']['mean'] - summary['metrics']['val_accuracy']['mean']
    print(f"\nAverage Train-Val Gap: {avg_gap*100:.2f}% ({'Healthy' if avg_gap > 0 and avg_gap < 0.15 else 'Check for overfitting/underfitting'})")
    
    # Save summary
    with open(os.path.join(experiment_dir, 'cv_summary.json'), 'w') as f:
        json.dump(summary, f, indent=4)
    
    print(f"\n✓ Results saved to: {experiment_dir}")
    
    return summary, experiment_dir

def main():
    parser = argparse.ArgumentParser(description='Train Electrode Classifier with Fixed K-Fold Cross-Validation')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Path to Classifications_data/Electrode_classifier directory')
    parser.add_argument('--output_dir', type=str, default='models/Electrode_Fixed',
                       help='Output directory for models and results')
    parser.add_argument('--epochs', type=int, default=60,
                       help='Number of training epochs (default: 60)')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size (default: 16)')
    parser.add_argument('--n_splits', type=int, default=5,
                       help='Number of CV folds (default: 5)')
    parser.add_argument('--model', type=str, default='VGG16', choices=['VGG16', 'ResNet50'],
                       help='Model architecture (default: VGG16)')
    parser.add_argument('--lr', type=float, default=5e-5,
                       help='Learning rate (default: 5e-5)')
    parser.add_argument('--unfreeze', type=int, default=10,
                       help='Number of top layers to unfreeze (default: 10)')
    parser.add_argument('--max_folds', type=int, default=None,
                       help='Maximum number of folds to run (default: None = all)')
    
    args = parser.parse_args()
    
    # Training parameters (optimized for electrode classification)
    params = {
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'unfreeze_layers': args.unfreeze,
        'max_folds': args.max_folds,
        'dropout_rate': 0.3,  # REDUCED from 0.5
        'l2_reg': 0.005,  # REDUCED from 0.01
        'early_stopping_patience': 10,  # Strict stopping to save time
        'lr_reduce_patience': 5,
    }
    
    print("\n" + "="*60)
    print("ELECTRODE CLASSIFIER TRAINING (FIXED VERSION)")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Data Directory: {args.data_dir}")
    print(f"  Output Directory: {args.output_dir}")
    print(f"  Number of Folds: {args.n_splits}")
    print(f"  Epochs: {params['epochs']}")
    print(f"  Batch Size: {params['batch_size']}")
    print(f"  Learning Rate: {params['learning_rate']}")
    print(f"  Unfrozen Layers: {params['unfreeze_layers']}")
    print(f"  Max Folds: {params['max_folds'] if params['max_folds'] else 'All'}")
    print(f"  Dropout Rate: {params['dropout_rate']} (reduced from 0.5)")
    print(f"  Dropout Rate: {params['dropout_rate']} (reduced from 0.5)")
    print(f"  L2 Regularization: {params['l2_reg']} (reduced from 0.01)")
    print(f"  Model Architecture: {args.model}")
    print(f"\nKey Fixes:")
    print(f"  ✓ Proper k-fold splitting (no data leakage)")
    print(f"  ✓ Minimal augmentation (brightness ±5%, noise ±3%)")
    print(f"  ✓ No destructive augmentations (phase shift, time masking removed)")
    print(f"  ✓ Reduced regularization for subtle features")

    # Add model type to params
    params['model_type'] = args.model
    
    # Train model
    summary, output_path = train_with_proper_kfold(
        args.data_dir,
        params,
        args.output_dir,
        n_splits=args.n_splits
    )
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)

if __name__ == "__main__":
    main()
