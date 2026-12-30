# Bundled DAGM 2007 partitions

These files come from *Weakly Supervised Learning for Industrial Optical Inspection* by Matthias Wieler, Tobias Hahn, and Fred A. Hamprecht (2007). They are distributed under the [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/). [Original dataset and citation](https://doi.org/10.5281/zenodo.12750201) · [Kaggle mirror used for these copies](https://www.kaggle.com/datasets/mhskjelvareid/dagm-2007-competition-dataset-optical-inspection)

| Domain | Bundled partitions | Use |
| --- | --- | --- |
| Class2 | Train, Test | Pooled training and evaluation |
| Class3 | Train, Test | Pooled training and evaluation |
| Class4 | Test | Evaluation on an unseen texture domain |
| Class5 | Test | Evaluation on an unseen texture domain |

Each partition contains 575 source images and its original `Label` directory. The image files, binary labels, and accompanying masks are included as distributed by the mirror. The enclosing directory layout and selection of partitions are the only packaging changes. Class1 is bundled separately under [data/raw/Class1](../raw/Class1).
