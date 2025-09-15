# -*- coding: utf-8 -*-
"""
==============================================================================
 K. N. Toosi University of Technology
 Machine Learning Course - Mini Project 2 (Finglish Version)
==============================================================================
Script Kamel baraye har 3 porseshe Mini Project 2.
"""

import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier, plot_tree

def setup_plot_directory():
    """Yek pooshe baraye zakhireye nemoodarha misazad."""
    if not os.path.exists('project2_plots'):
        os.makedirs('project2_plots')
        print("Poosheye 'project2_plots' sakhte shod.")

# =============================================================================
# Porseshe Avval: Tabaghe-bande Biz baraye Tashkhise Payamakhaye Spam
# =============================================================================
def porseshe_avval_naive_bayes():
    """Tamame marahele porseshe 1 marboot be Naive Bayes ra anjam midahad."""
    print("="*60)
    print("Ejraye Porseshe Avval: Tabaghe-bande Biz (Spam Detection)")
    print("="*60)

    # Piyade-sazi az sefr
    class MultinomialNB_az_Sefr:
        def __init__(self, alpha=1):
            self.alpha = alpha
            self.priors = {}
            self.likelihoods = {}
            self.vocabulary = set()

        def fit(self, X_train, y_train):
            X_train_processed = [self._preprocess(text) for text in X_train]
            for text in X_train_processed: self.vocabulary.update(text)
            vocab_size = len(self.vocabulary)
            total_samples = len(X_train)
            X_spam = [X_train_processed[i] for i, label in enumerate(y_train) if label == 'spam']
            X_ham = [X_train_processed[i] for i, label in enumerate(y_train) if label == 'ham']
            self.priors['spam'] = len(X_spam) / total_samples
            self.priors['ham'] = len(X_ham) / total_samples
            word_counts_spam = self._get_word_counts(X_spam)
            word_counts_ham = self._get_word_counts(X_ham)
            total_words_spam = sum(word_counts_spam.values())
            total_words_ham = sum(word_counts_ham.values())
            self.likelihoods['spam'] = {word: (word_counts_spam.get(word, 0) + self.alpha) / (total_words_spam + self.alpha * vocab_size) for word in self.vocabulary}
            self.likelihoods['ham'] = {word: (word_counts_ham.get(word, 0) + self.alpha) / (total_words_ham + self.alpha * vocab_size) for word in self.vocabulary}

        def predict(self, X_test):
            predictions = []
            for text in X_test:
                processed_text = self._preprocess(text)
                log_prob_spam = np.log(self.priors['spam'])
                log_prob_ham = np.log(self.priors['ham'])
                for word in processed_text:
                    if word in self.vocabulary:
                        log_prob_spam += np.log(self.likelihoods['spam'].get(word, 1e-9))
                        log_prob_ham += np.log(self.likelihoods['ham'].get(word, 1e-9))
                predictions.append('spam' if log_prob_spam > log_prob_ham else 'ham')
            return predictions

        def _preprocess(self, text):
            return re.sub(r'\W+', ' ', text.lower()).split()

        def _get_word_counts(self, documents):
            counts = {}
            for doc in documents:
                for word in doc:
                    counts[word] = counts.get(word, 0) + 1
            return counts

    try:
        url = 'https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv'
        df = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])
    except Exception as e:
        print(f"Khata dar bargozarie datasete Spam: {e}")
        return

    X, y = df['message'], df['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    nb_sefr = MultinomialNB_az_Sefr(alpha=1)
    nb_sefr.fit(X_train.tolist(), y_train.tolist())
    predictions_sefr = nb_sefr.predict(X_test.tolist())
    accuracy_sefr = np.mean(np.array(predictions_sefr) == y_test.values)
    print(f"Deghat (az sefr): {accuracy_sefr:.4f}\n")

    # Piyade-sazi ba Scikit-learn
    vectorizer = CountVectorizer(stop_words='english')
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    nb_sklearn = MultinomialNB(alpha=1.0)
    nb_sklearn.fit(X_train_vec, y_train)
    predictions_sklearn = nb_sklearn.predict(X_test_vec)
    accuracy_sklearn = accuracy_score(y_test, predictions_sklearn)
    
    print(f"Deghat (scikit-learn): {accuracy_sklearn:.4f}\n")
    print("Gozareshe Tabaghe-bandi (scikit-learn):")
    print(classification_report(y_test, predictions_sklearn, target_names=['ham', 'spam']))

# =============================================================================
# Porseshe Dovom: Tabaghe-bandie Arghame Dast-nevis ba KNN
# =============================================================================
def porseshe_dovom_knn():
    """Tamame marahele porseshe 2 marboot be KNN va PCA ra anjam midahad."""
    print("\n" + "="*60)
    print("Ejraye Porseshe Dovom: Tabaghe-bandie Argham ba KNN")
    print("="*60)

    try:
        print("Dar hale bargozarie datasete MNIST...")
        mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='liac-arff')
        print("Dataset bargozari shod.")
    except Exception as e:
        print(f"Khata dar bargozarie datasete MNIST: {e}")
        return
        
    X, y = mnist.data[:10000], mnist.target[:10000]
    y = y.astype(int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("Normal-sazi dadeha anjam shod.")

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

    k_values = range(1, 26, 2)
    accuracies = []
    print("\nDar hale peyda kardane behtarin k baraye KNN...")
    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
        knn.fit(X_train, y_train)
        accuracy = knn.score(X_test, y_test)
        accuracies.append(accuracy)
        print(f"Deghat baraye k={k}: {accuracy:.4f}")

    best_k = k_values[np.argmax(accuracies)]
    print(f"\nBehtarin k peyda shod: {best_k} ba deghate: {max(accuracies):.4f}")

    plt.figure(figsize=(10, 6))
    plt.plot(k_values, accuracies, marker='o', linestyle='--', color='b')
    plt.title('Deghate KNN baraye meghdarhaye mokhtalefe k')
    plt.xlabel('Tedade Hamsaye (k)')
    plt.ylabel('Deghat (Accuracy)')
    plt.xticks(k_values)
    plt.grid(True)
    plt.savefig('project2_plots/chart1_knn_vs_k.png', dpi=300)
    print("Nemoodare 1 dar 'project2_plots/chart1_knn_vs_k.png' zakhire shod.")
    plt.show()

    n_components_list = [20, 40, 60, 80, 100, 150, 200]
    pca_accuracies = []
    knn_optimal = KNeighborsClassifier(n_neighbors=best_k, n_jobs=-1)
    print("\nArzyabie KNN ba PCA baraye kaheshe bo'd...")
    for n in n_components_list:
        pca = PCA(n_components=n, random_state=42)
        X_train_pca = pca.fit_transform(X_train)
        X_test_pca = pca.transform(X_test)
        knn_optimal.fit(X_train_pca, y_train)
        accuracy = knn_optimal.score(X_test_pca, y_test)
        pca_accuracies.append(accuracy)
        print(f"Deghat ba {n} mo'allefeye PCA: {accuracy:.4f}")

    plt.figure(figsize=(10, 6))
    plt.plot(n_components_list, pca_accuracies, marker='o', linestyle='--', color='r')
    plt.title('Deghate KNN vs. Tedade Mo\'allefehaye PCA')
    plt.xlabel('Tedade Mo\'allefehaye PCA')
    plt.ylabel('Deghat (Accuracy)')
    plt.grid(True)
    plt.savefig('project2_plots/chart2_knn_vs_pca.png', dpi=300)
    print("Nemoodare 2 dar 'project2_plots/chart2_knn_vs_pca.png' zakhire shod.")
    plt.show()

# =============================================================================
# Porseshe Sevom: Tahlile Forosh ba Derakhte Tasmim
# =============================================================================
def porseshe_sevom_decision_tree():
    """Tamame marahele porseshe 3 marboot be Derakhte Tasmim ra anjam midahad."""
    print("\n" + "="*60)
    print("Ejraye Porseshe Sevom: Tahlile Forosh ba Derakhte Tasmim")
    print("="*60)

    try:
        # Linke eslah shode baraye dataset
        url_carseats = 'https://raw.githubusercontent.com/JWarmenhoven/ISLR-python/master/Notebooks/Data/Carseats.csv'
        df_sales = pd.read_csv(url_carseats)
        if 'Unnamed: 0' in df_sales.columns:
            df_sales = df_sales.drop('Unnamed: 0', axis=1)
    except Exception as e:
        print(f"Khata dar bargozarie datasete forosh: {e}")
        return
        
    print("5 satre avvale dataset:")
    print(df_sales.head())

    # Pish-pardazesh
    le = LabelEncoder()
    df_sales['Urban'] = le.fit_transform(df_sales['Urban'])
    df_sales['US'] = le.fit_transform(df_sales['US'])
    df_sales = pd.get_dummies(df_sales, columns=['ShelveLoc'], drop_first=True)
    df_sales['SalesCategory'] = pd.qcut(df_sales['Sales'], q=3, labels=['Low', 'Medium', 'High'])
    df_sales = df_sales.drop('Sales', axis=1)

    X = df_sales.drop('SalesCategory', axis=1)
    y = df_sales['SalesCategory']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    param_grid = {
        'criterion': ['gini', 'entropy'],
        'max_depth': [3, 4, 5, 6, 7, 8],
        'min_samples_leaf': [5, 10, 15, 20]
    }
    dt = DecisionTreeClassifier(random_state=42)
    grid_search = GridSearchCV(estimator=dt, param_grid=param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)

    print(f"\nBehtarin parameter-ha: {grid_search.best_params_}")
    best_tree = grid_search.best_estimator_
    y_pred_tree = best_tree.predict(X_test)
    
    print("\nGozareshe Tabaghe-bandi (Test Data):")
    print(classification_report(y_test, y_pred_tree))

    cm_tree = confusion_matrix(y_test, y_pred_tree, labels=best_tree.classes_)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_tree, annot=True, fmt='d', cmap='Blues', xticklabels=best_tree.classes_, yticklabels=best_tree.classes_)
    plt.title('Matrise Darham-rikhtegi - Derakhte Tasmim')
    plt.xlabel('Barchasbe Pishbini Shode')
    plt.ylabel('Barchasbe Vaghei')
    plt.savefig('project2_plots/chart3_dt_confusion_matrix.png', dpi=300)
    print("Nemoodare 3 dar 'project2_plots/chart3_dt_confusion_matrix.png' zakhire shod.")
    plt.show()

    plt.figure(figsize=(25, 15))
    plot_tree(best_tree, filled=True, feature_names=X.columns.tolist(), class_names=best_tree.classes_.tolist(), rounded=True, fontsize=10)
    plt.title("Derakhte Tasmime Behine-shode")
    plt.savefig('project2_plots/chart4_optimized_tree.png', dpi=300)
    print("Nemoodare 4 dar 'project2_plots/chart4_optimized_tree.png' zakhire shod.")
    plt.show()

if __name__ == '__main__':
    setup_plot_directory()
    porseshe_avval_naive_bayes()
    porseshe_dovom_knn()
    porseshe_sevom_decision_tree()
