# DynaCell infectomics shift

A small benchmark of the DynaCell virtual staining model, which predicts a nuclear stain from label-free phase images. It asks whether the predicted stain still separates Zika virus (ZIKV) treated A549 cells from mock treated ones, and whether the model works on another cell line, HEK293T.

## Overview

The pipeline:
- downloads 26 image tiles and two model checkpoints, and checks them against their checksums
- predicts the nuclear stain from the phase images
- scores it against the measured stain (PSNR, SSIM, NRMSE, PCC, Spectral PCC, Dice and IoU)
- extracts DynaCLR embeddings and simple phase statistics around each nucleus
- separates ZIKV from Mock with whole fields held out, and with a random split of the cells
- compares early with late frames, and A549 with HEK293T
- draws the figures

## Result

On A549 the virtual stain looks right. At 5 h it averages a PCC of 0.929 and a nuclear Dice of 0.939 against the measured stain.

It does not separate ZIKV from Mock. With whole fields held out it reaches an AUROC of 0.435 (95 per cent interval 0.298 to 0.608). The measured stain does no better, 0.487 (0.313 to 0.631), and simple phase statistics reach 0.606 (0.354 to 0.857). All four adjusted p-values are 1.

A random split hides part of this. It gives a higher AUROC for every feature set, and lifts the phase embeddings from 0.378 to 0.642.

On HEK293T the Dice is 0.638, against 0.935 for the A549 Mock fields at 5 h, a drop of 0.297 (0.249 to 0.345). PSNR falls by 15.9 dB, but only by 2.1 dB once the output scale is taken from A549.

![AUROC for ZIKV versus Mock with whole fields held out and with a random split of the cells](figures/05_leakage.png)

## Data

| dataset | what is used | source |
| --- | --- | --- |
| DynaCell A549 test set | 3 Mock and 3 ZIKV fields at 5, 11, 17 and 23 h | [AWS Open Data](https://registry.opendata.aws/dynacell/) |
| Mantis HEK293T | 2 HIST2H2BE fields at the first frame | [S-BIAD1287](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD1287) |
| DynaCell checkpoints | `vscyto3d_h2b.ckpt` and the DynaCLR embedding model | [Hugging Face](https://huggingface.co/biohub/DynaCell) |

The address, size and checksum of every downloaded part are in `data/manifest.tsv`.

## Directory structure

```text
dynacell_infectomics_shift_neurips2026/
  scripts/       the stages 01 to 07, the checks and their helpers
  tests/         the unit tests
  data/          the manifest and tile list, data/cache is not tracked
  results/       the tables behind every number
  figures/       the five figures, PNG and PDF
  logs/          time, memory and disk per stage, software versions
  run_all.sh     runs everything in order
```

## Requirements

- conda, the versions are in `environment.yml`
- 16 GB of memory, no GPU needed
- about 1.2 GB of free disk, plus the environment
- internet for the first run, up to 2.7 GB is fetched, no account needed

I ran it on Windows 11 with Git Bash and a local `.venv`, a fresh conda build has not been tested yet.

## Usage

```bash
git clone https://github.com/Qasim-Hussain-Code/dynacell_infectomics_shift_neurips2026.git
cd dynacell_infectomics_shift_neurips2026
conda env create -f environment.yml
conda activate dynacell_infectomics_shift_neurips2026
bash run_all.sh
```

- this tests one field, runs the unit tests and then every stage, it took 22 min on our laptop (Intel Core i7-13620H) with the checkpoints already downloaded
- `bash run_all.sh --smoke` runs the one field and the tests alone, a quick first look
- `python scripts/verify.py` checks the finished run
- `bash run_all.sh --refine` runs the sensitivity checks on a finished run, it took 91 s
- the time and memory of each stage are in `logs/runtime.tsv`

## Output

| file or folder | what is in it |
| --- | --- |
| `results/volumes.tsv` | image scores of every tile |
| `results/leakage.tsv` | AUROC with both splits, intervals and p-values |
| `results/contrasts.tsv` | changes over time, and HEK293T against A549 |
| `results/refinement/` | the sensitivity checks |
| `figures/` | the five figures |

## Limitations

- all Mock fields come from one well and all ZIKV fields from another, so an infection effect cannot be told from a well effect
- only six A549 and two HEK293T fields, so the intervals are wide
- the label is the treatment of the well, nothing here shows which cells were infected
- HEK293T also differs in microscope, marker and voxel size
- Dice compares automatic masks, nobody outlined the nuclei by hand

## Citation

- Kalinin AA, Zheng D, Theodoro TM, et al. The DynaCell Evaluation Suite for Dynamic 3D Virtual Staining of Live Cells. arXiv 2026. arXiv:2611.02324
- Ivanov IE, Hirata-Miyasaki E, Chandler T, et al. Mantis: High-throughput 4D imaging and analysis of the molecular and physical architecture of cells. PNAS Nexus 2024. doi:10.1093/pnasnexus/pgae323

## Licence

The code is under the MIT licence, see `LICENSE`. The A549 images are CC BY 4.0 and the DynaCell checkpoints are BSD 3-Clause, both from Biohub. The Mantis images are CC0.
