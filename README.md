# Structural Protein Sequences

Exploratory data analysis of the Protein Data Bank (PDB) structural dataset in Python: profiling 141,401 structure entries, auditing and imputing missing values, and visualizing how the structural variables relate to each other, as preparation for predicting a molecule's classification from its data values.

## Dataset

The [Protein Data Set on Kaggle](https://www.kaggle.com/datasets/shahir/protein-data-set) (download link in [datasets/dataset.md](datasets/dataset.md)). This project works with the characteristics file: **141,401 entries × 14 variables**.

| Variable | Description |
| --- | --- |
| structureId | identity of the structure |
| classification | classification type |
| experimentalTechnique | technique of experiment |
| macromoleculeType | type of macromolecule |
| residueCount | number of residues |
| resolution | amount of resolution |
| structureMolecularWeight | molecular weight |
| crystallizationMethod | method of crystallization |
| crystallizationTempK | crystallization temperature in Kelvin |
| densityMatthews | crystalline density |
| densityPercentSol | resolution ratio by density |
| pdbxDetails | detail about row (dropped during analysis) |
| phValue | pH value |
| publicationYear | published year |

Missing data is uneven: `resolution` is present for 128,589 entries, `phValue` for 105,110, and `crystallizationMethod` for 96,242, which is why missing-value handling is a central part of the analysis.

<img width="196" alt="Missing value table" src="https://github.com/IDrDomino/Structural-Protein-Sequences/assets/154571800/5b8e0429-87e1-47fd-ac58-5817fb149bfa">

## What the analysis does

1. **Profiles the data** (`df.info`) and drops the free-text `pdbxDetails` column.
2. **Audits missing values** with a styled table of missing counts and percentages per column (Missingno is also imported for missing-data visualization).
3. **Visualizes relationships**: a pairplot across columns and a correlation heatmap.
4. **Examines macromolecule types**: a pie chart of the top 5 types. Proteins are the most prevalent type of molecule in the dataset.
5. **Prepares train/test data** (80/20 split) and imputes missing values: `macromoleculeType` filled with the mode, and `resolution` filled with random uniform values drawn between the column's standard deviation and mean. KNN imputation and label/category encoding (scikit-learn, category-encoders) are part of the imported preparation toolkit.

## Key findings

- **densityMatthews and densityPercentSol correlate at 0.84**, the strongest association in the data.
- **structureMolecularWeight and residueCount correlate at 0.55**.
- Proteins are the most prevalent macromolecule type.

![Pairplot](https://github.com/IDrDomino/Structural-Protein-Sequences/assets/154571800/acc7ef58-7721-438e-a9ef-b51b528882bc)

![Correlation heatmap](https://github.com/IDrDomino/Structural-Protein-Sequences/assets/154571800/f9da61e4-1cf6-43a9-bf42-92af0ddc2dae)

![Macromolecule type chart](https://github.com/IDrDomino/Structural-Protein-Sequences/assets/154571800/78db3900-7cfa-4096-9d29-733732d685bc)

## Installation

```bash
git clone https://github.com/IDrDomino/Structural-Protein-Sequences.git
cd Structural-Protein-Sequences
pip install -r requirements.txt
```

## Usage

Download the dataset from Kaggle (link above), then run:

```bash
python structural_protein_analysis.py path/to/pdb_data.csv
```

Add `--plot` to also display the pairplot, correlation heatmap, and macromolecule-type pie chart.

## Repository structure

- `structural_protein_analysis.py` — the analysis as a runnable script (originally developed as a Kaggle notebook)
- `datasets/dataset.md` — dataset source and download link
- `requirements.txt` — Python dependencies

## Author

Antonio Domino — M.S. Human Genetics and Genomics. More bioinformatics projects: [github.com/IDrDomino](https://github.com/IDrDomino)

## License

MIT — see [LICENSE](LICENSE).
