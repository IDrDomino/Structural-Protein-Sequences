#!/usr/bin/env python3
"""Structural Protein Sequences: exploratory data analysis.

Exploratory analysis of the Protein Data Bank (PDB) structural dataset
(the characteristics file from the Kaggle dataset linked in
datasets/dataset.md): 141,401 entries described by 14 variables such as
classification, experimental technique, macromolecule type, residue
count, resolution, and molecular weight.

The analysis:
    - profiles the dataset (df.info, variable descriptions in README)
    - drops the free-text pdbxDetails column
    - tabulates missing values per column (count and percent)
    - visualizes the data: pairplot, correlation heatmap, and a
      macromolecule-type pie chart
    - prepares an 80/20 train/test split and imputes missing values:
      macromoleculeType filled with the mode, resolution filled with
      random uniform values between its standard deviation and mean
      (the approach prototyped in the original notebook)

Key findings from the original analysis:
    - densityMatthews and densityPercentSol correlate at 0.84
    - structureMolecularWeight and residueCount correlate at 0.55
    - proteins are the most prevalent macromolecule type

Usage:
    python structural_protein_analysis.py DATASET_CSV [--plot]
"""

import argparse
import warnings

import numpy as np  # linear algebra
import pandas as pd  # data processing, CSV file I/O (e.g. pd.read_csv)
import seaborn as sns  # visualization
import matplotlib.pyplot as plt  # visualization
import missingno as msno  # visualization for missing values
from sklearn.model_selection import train_test_split  # train and test split
from sklearn.impute import KNNImputer  # filling missing data with KNN method
from sklearn.preprocessing import LabelEncoder  # label encoding for categorical values
import category_encoders as ce

warnings.filterwarnings("ignore")  # ignore warnings


# Missing Value Table
def missing_value_table(df):
    missing_value = df.isna().sum().sort_values(ascending=False)
    missing_value_percent = 100 * df.isna().sum() // len(df)
    missing_value_table = pd.concat([missing_value, missing_value_percent], axis=1)
    missing_value_table_return = missing_value_table.rename(
        columns={0: 'Missing Values', 1: '% Value'})
    cm = sns.light_palette("lightgreen", as_cmap=True)
    missing_value_table_return = missing_value_table_return.style.background_gradient(cmap=cm)
    return missing_value_table_return


def correlation_heatmap(df):
    corr = df.corr(numeric_only=True)
    plt.figure(figsize=(12, 5))
    sns.heatmap(corr, annot=True)
    plt.show()


def macromolecule_type_chart(df):
    plt.figure(figsize=(20, 18))
    ex = df.macromoleculeType.value_counts(ascending=False)[:5]
    figureObject, axesObject = plt.subplots()
    explode = (0.2, 0.5, 0.5, 0.5, 0.5)
    plt.title("Macro Molecule Type", color='darkblue', fontsize=15)

    axesObject.pie(ex.values,
                   labels=ex.index,
                   shadow=True,
                   explode=explode,
                   autopct='%.1f%%',
                   wedgeprops={'linewidth': 3, 'edgecolor': "orange"})

    axesObject.axis('equal')
    plt.show()


def impute_missing(x_train, x_test):
    """Missing-value imputation prototyped in the original notebook.

    macromoleculeType is filled with the mode; resolution is filled with
    random values drawn uniformly between the column's standard
    deviation and mean, separately for train and test.
    """
    x_train = x_train.copy()
    x_test = x_test.copy()

    x_train['macromoleculeType'] = x_train['macromoleculeType'].fillna(
        x_train['macromoleculeType'].mode()[0])
    x_test['macromoleculeType'] = x_test['macromoleculeType'].fillna(
        x_test['macromoleculeType'].mode()[0])

    x_train_resol_std, x_train_resol_mean = x_train.resolution.std(), x_train.resolution.mean()
    random = np.random.uniform(x_train_resol_std, x_train_resol_mean, len(x_train))
    x_train.resolution = x_train.resolution.mask(x_train.resolution.isnull(), random)

    x_test_resol_std, x_test_resol_mean = x_test.resolution.std(), x_test.resolution.mean()
    random = np.random.uniform(x_test_resol_std, x_test_resol_mean, len(x_test))
    x_test.resolution = x_test.resolution.mask(x_test.resolution.isnull(), random)

    return x_train, x_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_csv", help="Path to the PDB characteristics CSV")
    parser.add_argument("--plot", action="store_true",
                        help="Show the pairplot, correlation heatmap, and pie chart")
    args = parser.parse_args()

    # load file
    df = pd.read_csv(args.dataset_csv)
    df.info()

    # Removing unnecessary column (pdbxDetails)
    df.drop("pdbxDetails", axis=1, inplace=True)

    print(missing_value_table(df))

    if args.plot:
        sns.pairplot(df)
        sns.set(style="ticks", color_codes=True)
        plt.show()
        correlation_heatmap(df)
        macromolecule_type_chart(df)

    x_train, x_test = train_test_split(df, test_size=0.2)
    x_train, x_test = impute_missing(x_train, x_test)
    print("Train rows:", len(x_train), "| Test rows:", len(x_test))


if __name__ == "__main__":
    main()
