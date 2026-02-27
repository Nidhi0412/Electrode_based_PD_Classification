import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import matplotlib.pyplot as plt
from matplotlib import cm
import scipy.ndimage
import glob

import argparse

# --- CONFIGURATION (Defaults) ---
BASE_PATH = '/home/nidhi/Langchain_tutorials/Practice/GenAI_APP/My_Project'
TEST_DIR = os.path.join(BASE_PATH, 'Classifications_data/Electrode_classifier/Test')
OUTPUT_DIR = os.path.join(BASE_PATH, 'outputs/Electrode_Analysis/gradcam')
os.makedirs(OUTPUT_DIR, exist_ok=True)
CLASS_NAMES = ['Flat_type', 'Pointed_type']

class GradCAM:
    def __init__(self, model, layer_name=None):
        self.model = model
        
        # Auto-detect layer if not provided
        if layer_name is None:
            if 'resnet50' in model.name.lower() or len(model.layers) > 100: # Simple heuristic
                layer_name = 'conv5_block3_out' 
                print(f"Auto-detected ResNet50. Using layer: {layer_name}")
            else:
                layer_name = 'block5_conv3'
                print(f"Auto-detected VGG16. Using layer: {layer_name}")
        
        self.layer_name = layer_name
        self.grad_model = Model(
            inputs=[model.inputs],
            outputs=[model.get_layer(layer_name).output, model.output]
        )
    
    def compute_heatmap(self, img_array, class_idx=None, eps=1e-8):
        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(img_array)
            # Binary Sigmoid Logic:
            # model output is shape (1, 1). value is P(Class 1).
            # If we want heatmap for Class 1 (Pointed), we take the output directly.
            # If we want heatmap for Class 0 (Flat), we take (1 - output).
            # However, for simplicity in standard Grad-CAM for binary:
            # We compute gradients of the *active* output node.
            
            # Here, we only have one node. The gradient will show what increases P(Pointed).
            class_output = predictions[0][0]
        
        # Calculate gradients of the output with respect to the last conv layer
        grads = tape.gradient(class_output, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs.numpy()[0]
        pooled_grads = pooled_grads.numpy()
        
        # Weight the channels
        for i in range(pooled_grads.shape[-1]):
            conv_outputs[:, :, i] *= pooled_grads[i]
        
        # Average and ReLU
        heatmap = np.mean(conv_outputs, axis=-1)
        heatmap = np.maximum(heatmap, 0) / (np.max(heatmap) + eps)
        return heatmap

    def overlay_heatmap(self, img_path, heatmap, alpha=0.4):
        img = plt.imread(img_path)
        if img.max() > 1.0: img = img / 255.0
        
        # Remove alpha channel if present
        if img.shape[-1] == 4:
            img = img[:, :, :3]
            
        heatmap_rescaled = np.uint8(255 * heatmap)
        jet = cm.get_cmap("jet")
        jet_colors = jet(np.arange(256))[:, :3]
        jet_heatmap = jet_colors[heatmap_rescaled]
        
        # Resize heatmap to match image
        zoom_factors = [img.shape[0]/heatmap.shape[0], img.shape[1]/heatmap.shape[1], 1]
        jet_heatmap = scipy.ndimage.zoom(jet_heatmap, zoom_factors, order=1)
        
        output = (1 - alpha) * img + alpha * jet_heatmap
        return output

def preprocess_image(img_path):
    img = load_img(img_path, target_size=(224, 224))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array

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

def main():
    parser = argparse.ArgumentParser(description='Generate Grad-CAM for Electrode Classifier')
    parser.add_argument('--model_path', type=str, required=False,
                       default=os.path.join(BASE_PATH, 'models/Electrode_Final_Models/Electrode_VGG16_Fixed_20251226_151734/fold_1/best_weights.h5'),
                       help='Path to the model weights file (.h5)')
    parser.add_argument('--model_type', type=str, default='VGG16', choices=['VGG16', 'ResNet50'],
                       help='Model architecture type (VGG16 or ResNet50)')
    
    args = parser.parse_args()
    
    print(f"Loading weights from {args.model_path}")
    if not os.path.exists(args.model_path):
        print(f"Error: Model file not found at {args.model_path}")
        return

    # Build correct architecture
    if args.model_type == 'ResNet50':
        model = build_resnet50_architecture()
    else:
        model = build_vgg16_architecture()
        
    model.load_weights(args.model_path)
    
    # Initialize GradCAM (will auto-detect layer based on model)
    grad_cam = GradCAM(model)

    # Process 3 random images from each class
    for cls in CLASS_NAMES:
        cls_dir = os.path.join(TEST_DIR, cls)
        all_samples = glob.glob(os.path.join(cls_dir, '*.png'))
        
        # Pick 3 random samples
        samples = np.random.choice(all_samples, 3, replace=False) if len(all_samples) >= 3 else all_samples
        
        print(f"\nProcessing Class: {cls}")
        for i, img_path in enumerate(samples):
            fname = os.path.basename(img_path)
            img_array = preprocess_image(img_path)
            
            # Predict
            pred = model.predict(img_array, verbose=0)[0][0]
            pred_label = 'Pointed_type' if pred > 0.5 else 'Flat_type'
            confidence = pred if pred > 0.5 else 1 - pred
            
            # Compute Heatmap
            heatmap = grad_cam.compute_heatmap(img_array)
            output_img = grad_cam.overlay_heatmap(img_path, heatmap)
            
            # Plot
            plt.figure(figsize=(10, 5))
            plt.subplot(1, 2, 1)
            img_orig = plt.imread(img_path)
            plt.imshow(img_orig)
            plt.title(f'Original: {cls}\n({fname})', fontsize=10)
            plt.axis('off')
            
            plt.subplot(1, 2, 2)
            plt.imshow(output_img)
            plt.title(f'{args.model_type} Grad-CAM: {pred_label}\nConf: {confidence:.2%}', fontsize=12, fontweight='bold')
            plt.axis('off')
            
            save_path = os.path.join(OUTPUT_DIR, f'gradcam_{args.model_type}_{cls}_{i+1}.png')
            plt.savefig(save_path, bbox_inches='tight')
            plt.close()
            print(f"Saved visualization to {save_path}")

    print(f"\nGrad-CAM generation complete. Check {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
