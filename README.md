# ISTAT-PF

ISTAT-PF reconstructs the joint distribution of building classes (3 materials × 9 epochs of construction × 4 floor classes) for census sections from ISTAT 2011 census data.

## Procedure

1. **Locality prior** (`locality_prior.py`). Within a census section, material, epoch and floors are taken as independent. Summing the product of the three section margins over the sections of a census locality (inhabited centre, inhabited nucleus, productive area or scattered houses),

   P<sub>l</sub> ∝ Σ<sub>s∈l</sub> m<sub>s</sub> ⊗ e<sub>s</sub> ⊗ f<sub>s</sub> / N<sub>s</sub><sup>2</sup>,

   gives the prior of the locality, whose associations come from how the margins vary across its sections. Each section starts from the prior of its locality.
2. **Floor profiles** (`floor_profile.py`). The floor–material association of each section prior is replaced by the one given by a floor profile per material–epoch class, common to the province and estimated by maximum likelihood on the floor margins of its sections.
3. **IPF** (`ipf.py`). Each cycle rescales every section to its material, epoch and floor margins, and then the sum of the sections of the province to the provincial material–epoch distribution (`provincial_distribution.py`). The fit stops when every section margin is matched within 0.05 buildings and every cell of the provincial distribution within 1 building (at most 1000 cycles).
4. **Integer output** (`ipf.py`). A controlled rounding of each section keeps its margins; buildings are then swapped between the cells of the same section until the integer output matches the provincial distribution exactly.

Without the provincial distribution, only the census section data are used: the floor profiles take the material–epoch composition of each section from its locality prior, the IPF fits the section margins only, and no swap follows the rounding. The material–epoch association then comes from the locality prior alone, which underestimates it, so the result is less accurate than with the provincial distribution.

## Requirements

Python 3 with numpy and pandas:

```
pip install -r requirements.txt
```

Tested with Python 3.14, numpy 2.4 and pandas 2.3.

## Data

The ISTAT census data are not redistributed in this repository; they can be obtained from ISTAT (https://www.istat.it). The inputs are placed under `data/`:

1. **Census section data**: the 2011 census variables by census section (*Basi territoriali e variabili censuarie*), archive `dati-cpa_2011.zip`. Either put the archive in `data/`, and the regional files are extracted into `data/census/` at the first run, or put the files `R01_indicatori_2011_sezioni.csv` … `R20_indicatori_2011_sezioni.csv` directly in `data/census/`. Columns used: `PROVINCIA`, `COMUNE`, `PROCOM`, `SEZ2011`, `CODLOC` and the residential buildings `E5`–`E20` (`E5`–`E7` by material, `E8`–`E16` by epoch, `E17`–`E20` by number of floors).

2. **Provincial material–epoch distribution** (optional): the number of residential buildings of each province by epoch of construction (2011 census), in three CSV files, one per material, in `data/provincial/`: `me_masonry.csv` (load-bearing masonry), `me_rc.csv` (reinforced concrete) and `me_other.csv` (other materials). Each file has one row per province:

   ```
   province,before_1919,1919_1945,1946_1960,1961_1970,1971_1980,1981_1990,1991_2000,2001_2005,after_2005,total
   ```

   Province names are those of the census files; case, accents and spacing are ignored. The separator can be a comma or a semicolon. The `total` column is optional: when given, a single missing value of a row is recovered from it.

```
data/
├── dati-cpa_2011.zip        (or census/R01_indicatori_2011_sezioni.csv ... R20_...)
└── provincial/
    ├── me_masonry.csv
    ├── me_rc.csv
    └── me_other.csv
```

## Usage

```
python ipf.py --province "Genova"
python ipf.py --province "Genova" --municipality "Genova"
```

Names are those of the census files (case-insensitive). The whole province is always fitted, because the floor profiles are common to the province and the provincial distribution couples its sections; with `--municipality` only the sections of that municipality are written. Other paths can be given on the command line (`python ipf.py --help`).

## Output

In `data/output/<PROVINCE>[_<MUNICIPALITY>]/`:

- `building_stock_disaggregated.csv`: integer building counts, one row per census section;
- `building_stock_disaggregated_float.csv`: the fractional IPF solution (4 decimals), which matches the section margins, and the provincial distribution if given, within the convergence tolerances.

`Section_ID` is the national code of the census section (`SEZ2011`), so the output joins the ISTAT census section boundaries. The other 108 columns are named `M{m}_F{f}_E{e}`:

| index | m: material | f: floors | e: epoch |
|---|---|---|---|
| 1 | load-bearing masonry | 1 | before 1919 |
| 2 | reinforced concrete | 2 | 1919–1945 |
| 3 | other | 3 | 1946–1960 |
| 4 | | 4 or more | 1961–1970 |
| 5 | | | 1971–1980 |
| 6 | | | 1981–1990 |
| 7 | | | 1991–2000 |
| 8 | | | 2001–2005 |
| 9 | | | after 2005 |

## License

The code is released under the MIT License (see `LICENSE`).
