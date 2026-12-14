# Data

No data is stored in this repository. Download the MATLAB files from the
[Hyperspectral Remote Sensing Scenes page (Grupo de Inteligencia Computacional, UPV/EHU)](https://ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes)
and put them in `data/raw/` with these names.

| Scene | Cube file (variable) | Label file (variable) |
|---|---|---|
| Indian Pines (primary) | `Indian_pines_corrected.mat` (`indian_pines_corrected`), 5.7 MB | `Indian_pines_gt.mat` (`indian_pines_gt`), 1.1 KB |
| Pavia University | `PaviaU.mat` (`paviaU`), 33.2 MB | `PaviaU_gt.mat` (`paviaU_gt`), 10.7 KB |
| Salinas | `Salinas_corrected.mat` (`salinas_corrected`), 25.3 MB | `Salinas_gt.mat` (`salinas_gt`), 4.2 KB |

Then run `python scripts/check_dataset.py`. It compares shape and per-class counts with the
published values and records a SHA-256 of each file. It refuses files that do not match.

## Format
- Cube: `Height x Width x Bands` array of sensor values.
- Labels: `Height x Width` integers; `0` = unlabelled, `1..n` = class.
- The MATLAB files hold no wavelength vector, so plots use band index.

## Licence
The EHU page states no licence. The original 220-band Indian Pines release at
[Purdue PURR (doi:10.4231/R7RX991C)](https://purr.purdue.edu/publications/1947) is marked CC0 1.0;
that is a different file format (GeoTIFF) from the MATLAB version used here. For the Pavia and
Salinas scenes, check terms yourself before redistributing.
