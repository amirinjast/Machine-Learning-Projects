# -*- coding: utf-8 -*-
"""
==============================================================================
 K. N. Toosi University of Technology
 Machine Learning Course - Mini Project 3
==============================================================================
This script provides a complete solution for Mini Project 3, covering:
1.  SVM for Beijing Air Quality classification.
2.  Dimensionality Reduction (PCA, LDA) on the Fashion MNIST dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from imblearn.over_sampling import SMOTE
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

def setup_directories():
    """Creates directories for saving plots and data if they don't exist."""
    if not os.path.exists('project3_plots'):
        os.makedirs('project3_plots')
        print("Poosheye 'project3_plots' sakhte shod.")
    if not os.path.exists('project3_data'):
        os.makedirs('project3_data')
        print("Poosheye 'project3_data' sakhte shod.")

# =============================================================================
# Bakhshe Avval: SVM baraye Tahlile Keyfiate Havaye Pekan
# =============================================================================
def part_one_svm_beijing_air_quality():
    """
    Executes all steps for the first part of the project: SVM on air quality data.
    """
    print("\n" + "="*70)
    print("Shoro'e Bakhshe Avval: SVM baraye Tahlile Keyfiate Havaye Pekan")
    print("="*70)

    # --- Ghadam 1 & 2: Pish-pardazesh va Mohandesie Vizhegi ---
    try:
        url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00381/PRSA_data_2010.1.1-2014.12.31.csv'
        df = pd.read_csv(url)
    except Exception as e:
        print(f"Khata dar bargozarie dataset: {e}")
        return

    df['pm2.5'].fillna(method='ffill', inplace=True)
    df = pd.get_dummies(df, columns=['cbwd'], prefix='wind')
    Q1, Q3 = df['pm2.5'].quantile(0.25), df['pm2.5'].quantile(0.75)
    IQR = Q3 - Q1
    upper_bound = Q3 + 1.5 * IQR
    df['pm2.5'] = df['pm2.5'].clip(upper=upper_bound)
    
    bins = [-np.inf, 50, 100, 150, 200, 300, np.inf]
    labels = ['Good', 'Moderate', 'Unhealthy for Sensitive', 'Unhealthy', 'Very Unhealthy', 'Hazardous']
    df['AQI_Category'] = pd.cut(df['pm2.5'], bins=bins, labels=labels, right=False)
    
    df['datetime'] = pd.to_datetime(df[['year', 'month', 'day', 'hour']])
    df.set_index('datetime', inplace=True)
    
    df['pm2.5_lag_2h'] = df['pm2.5'].shift(2)
    df['pm2.5_lag_24h'] = df['pm2.5'].shift(24)
    df['pm2.5_rolling_mean_24h'] = df['pm2.5'].rolling(window=24).mean()
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24.0)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24.0)
    df['season'] = df.index.quarter
    df['day_of_week'] = df.index.dayofweek
    df.fillna(method='bfill', inplace=True)
    print("Pish-pardazesh va Mohandesie Vizhegi anjam shod.")
    
    # Zakhire kardane dataframe-e naha'i
    df.to_csv('project3_data/beijing_aq_engineered.csv')
    print("Dataframe-e mohandesi shode dar 'project3_data/beijing_aq_engineered.csv' zakhire shod.")

    # --- Ghadam 3: Amade-sazie Naha'i baraye Model ---
    features_to_drop = ['No', 'year', 'month', 'day', 'hour', 'pm2.5']
    df_model = df.drop(columns=features_to_drop)
    
    le = LabelEncoder()
    df_model['AQI_Category_encoded'] = le.fit_transform(df_model['AQI_Category'])
    
    X = df_model.drop(columns=['AQI_Category', 'AQI_Category_encoded'])
    y = df_model['AQI_Category_encoded']

    X_train_temp, X_test, y_train_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_temp, y_train_temp)
    
    X_train, X_val, y_train, y_val = train_test_split(X_train_resampled, y_train_resampled, test_size=0.18, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    print("Amade-sazi dade-ha baraye model anjam shod.")

    # --- Ghadam 4: Behine-sazi va Arzyabie Naha'i SVM ---
    param_grid = {'C': [1, 10, 100], 'gamma': [0.1, 0.01, 0.001]}
    print("\nShoro'e GridSearchCV baraye peyda kardane behtarin parameter-ha...")
    grid_search = GridSearchCV(SVC(kernel='rbf', random_state=42), param_grid, cv=3, verbose=2, n_jobs=-1)
    grid_search.fit(X_train, y_train)

    print(f"\nBehtarin parameter-haye peyda shode: {grid_search.best_params_}")
    best_svm = grid_search.best_estimator_

    print("\n--- Arzyabie Naha'i bar rooye Test Set ---")
    y_pred_test = best_svm.predict(X_test)
    
    print("\nGozareshe Tabaghe-bandi Naha'i (Test Set):")
    print(classification_report(y_test, y_pred_test, target_names=le.classes_))

    cm_test = confusion_matrix(y_test, y_pred_test)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_test, annot=True, fmt='d', cmap='viridis', xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title("Matrise Darham-rikhtegi Naha'i - Optimized SVM (RBF)")
    plt.xlabel('Barchasbe Pishbini Shode')
    plt.ylabel('Barchasbe Vaghei')
    plt.savefig('project3_plots/plot_svm_final_confusion_matrix.png', dpi=300)
    print("Nemoodare Matrise Darham-rikhtegi dar 'project3_plots/plot_svm_final_confusion_matrix.png' zakhire shod.")
    plt.show()

# =============================================================================
# Bakhshe Dovom: Kasheshe Bo'd rooye Fashion MNIST
# =============================================================================
def part_two_dimensionality_reduction_fashion_mnist():
    """
    Executes all steps for the second part of the project: Dimensionality Reduction.
    """
    print("\n" + "="*70)
    print("Shoro'e Bakhshe Dovom: Kasheshe Bo'd rooye Fashion MNIST")
    print("="*70)

    # --- Ghadam 1: Bargozari va Afzoodane Noise ---
    try:
        fashion_mnist = fetch_openml(name='Fashion-MNIST', version=1, as_frame=False, parser='liac-arff')
        X, y = fashion_mnist.data, fashion_mnist.target.astype(int)
    except Exception as e:
        print(f"Khata dar bargozarie dataset: {e}")
        return

    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    
    X_noisy = X + 0.2 * np.random.normal(loc=0.0, scale=255.0, size=X.shape)
    X_noisy = np.clip(X_noisy, 0., 255.)

    # --- Ghadam 2: Piyade-sazie PCA az Sefr ---
    class PCA_from_scratch:
        def __init__(self, n_components):
            self.n_components = n_components
            self.components = None
            self.mean = None

        def fit(self, X):
            # 1. Standardize data
            self.mean = np.mean(X, axis=0)
            X_centered = X - self.mean
            # 2. Covariance matrix
            cov_matrix = np.cov(X_centered, rowvar=False)
            # 3. Eigenvectors and eigenvalues
            eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
            # 4. Sort eigenvectors
            sorted_indices = np.argsort(eigenvalues)[::-1]
            sorted_eigenvectors = eigenvectors[:, sorted_indices]
            # 5. Store principal components
            self.components = sorted_eigenvectors[:, :self.n_components]

        def transform(self, X):
            X_centered = X - self.mean
            return np.dot(X_centered, self.components)

    # --- Ghadam 3: Tahlile Varianse Tozih Dade Shode ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    pca_full = PCA(n_components=None, random_state=42)
    pca_full.fit(X_scaled)
    
    plt.figure(figsize=(10, 6))
    plt.bar(range(1, 101), pca_full.explained_variance_ratio_[:100], alpha=0.7, label='Varianse Tak Mo\'allefe')
    plt.plot(range(1, 101), np.cumsum(pca_full.explained_variance_ratio_)[:100], 'r-o', label='Varianse Tajamo\'i')
    plt.ylabel('Nesbate Varianse Tozih Dade Shode')
    plt.xlabel('Tedad-e Mo\'allefe-haye Asli')
    plt.title('Varianse Tozih Dade Shode tavasote Mo\'allefe-haye Asli')
    plt.legend()
    plt.grid(True)
    plt.savefig('project3_plots/plot_pca_explained_variance.png', dpi=300)
    print("Nemoodare Varianse Tozih Dade Shode dar 'project3_plots/plot_pca_explained_variance.png' zakhire shod.")
    plt.show()

    # --- Ghadam 4: Bazsazie Tasavire Noise-dar ---
    pca_reconstruct = PCA(n_components=100, random_state=42)
    X_noisy_scaled = scaler.fit_transform(X_noisy)
    X_noisy_pca = pca_reconstruct.fit_transform(X_noisy_scaled)
    X_reconstructed = pca_reconstruct.inverse_transform(X_noisy_pca)
    X_reconstructed = scaler.inverse_transform(X_reconstructed) # Bargardandan be meghyase asli

    # Namayeshe natayej bazsazi
    plt.figure(figsize=(10, 4))
    plt.suptitle("Bazsazie Tasavire Noise-dar ba PCA", fontsize=16)
    for i in range(10):
        idx = np.where(y == i)[0][0]
        # Tasvire asli
        ax = plt.subplot(3, 10, i + 1)
        plt.imshow(X[idx].reshape(28, 28), cmap='gray')
        if i == 0: plt.ylabel("Asli")
        ax.get_xaxis().set_visible(False); ax.get_yaxis().set_visible(False)
        # Tasvire noise-dar
        ax = plt.subplot(3, 10, i + 11)
        plt.imshow(X_noisy[idx].reshape(28, 28), cmap='gray')
        if i == 0: plt.ylabel("Noise-dar")
        ax.get_xaxis().set_visible(False); ax.get_yaxis().set_visible(False)
        # Tasvire bazsazi shode
        ax = plt.subplot(3, 10, i + 21)
        plt.imshow(X_reconstructed[idx].reshape(28, 28), cmap='gray')
        if i == 0: plt.ylabel("Bazsazi Shode")
        ax.get_xaxis().set_visible(False); ax.get_yaxis().set_visible(False)
    plt.savefig('project3_plots/plot_pca_reconstruction.png', dpi=300)
    print("Tasavire Bazsazi Shode dar 'project3_plots/plot_pca_reconstruction.png' zakhire shodand.")
    plt.show()
    
    # --- Ghadam 5: Piyade-sazie LDA va Moghayese ---
    lda = LDA(n_components=2)
    X_lda = lda.fit_transform(X_scaled, y) # LDA be label-ha niaz darad

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    # PCA Plot
    scatter1 = ax1.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='tab10', alpha=0.7, s=10)
    ax1.set_title("Kaheshe Bo'd ba PCA")
    ax1.set_xlabel("PC1"); ax1.set_ylabel("PC2")
    ax1.grid(True)
    # LDA Plot
    scatter2 = ax2.scatter(X_lda[:, 0], X_lda[:, 1], c=y, cmap='tab10', alpha=0.7, s=10)
    ax2.set_title("Kaheshe Bo'd ba LDA")
    ax2.set_xlabel("LD1"); ax2.set_ylabel("LD2")
    ax2.grid(True)
    
    fig.legend(handles=scatter1.legend_elements()[0], labels=class_names, title="Classes", loc='upper right')
    plt.savefig('project3_plots/plot_pca_vs_lda.png', dpi=300)
    print("Nemoodare Moghayeseye PCA va LDA dar 'project3_plots/plot_pca_vs_lda.png' zakhire shod.")
    plt.show()


if __name__ == '__main__':
    setup_directories()
    
    # Ejraye Bakhshe Avval
    part_one_svm_beijing_air_quality()
    
    # Ejraye Bakhshe Dovom
    part_two_dimensionality_reduction_fashion_mnist()
