This repository contains the core implementation of the IA-DCLF framework used in our paper.



## Requirements

-python 3.10.19

-pytorch 2.5.1

-torch-geometric 2.7.0

-numpy 2.2.6

-pandas 2.3.3

-lightgbm 4.6.0



## File Structure

- SGM.py--Build subgraphs and extract static features
- DTSC.py--Extract dynamic features with PELT slicing
- IDCL.py--Train supervised contrastive learning model
- fine_tuning.py--Fine-tune with LightGBM classifier

