# Official documents on type-certificate data sheets (TCDS)

Downloaded 2026-10-31. Cite these for what a TCDS is and what it prints; the individual data sheets that the project
read numbers from are listed in `../airframe_facts_sources.md` and `docs/reference_speeds/README.md`.
PDFs are git-ignored: `bash download.sh` fetches them again (it never overwrites a file).

| File | Document | bib key | Read for | sha256 |
|---|---|---|---|---|
| `FAA_Order_8110.4C_CHG_7_Type_Certification.pdf` | FAA Order 8110.4C, *Type Certification*, Change 7, effective 2023-10-20 (177 pp.). https://www.faa.gov/documentLibrary/media/Order/Order_8110.4C_CHG_7.pdf | `faa2023order81104c` | Paragraph 3-3 (pp. 70–77): the content of a TCDS — (1) Engine, (3) Engine Limits (take-off and maximum continuous ratings), (7) Airspeed Limits, (12) Maximum Weights, (18) Maximum Operating Altitude, (19) Control Surface Movements | `12d96559b86bef5eba9ba2ac0309a8ca58c0121b7055a6238b867bda7dbd5dd4` |
| `FAA_Order_8110.121_TCDS_Notes.pdf` | FAA Order 8110.121, *Type Certificate Data Sheet (TCDS) Notes*, effective 2015-10-15. https://www.faa.gov/documentLibrary/media/Order/FAA_Order_8110.121.pdf | `faa2015order8110121` | Paragraph 5.a: the TCDS is part of the type certificate (14 CFR 21.41) and "provides a concise definition of a type-certificated product" | `f5f02b584306ec9450e6ad43e39011f6430453f4de768817a87f2bb631ea7d59` |
| `EASA_Easy_Access_Rules_Part21_Rev_2025-11.pdf` | EASA, *Easy Access Rules for Initial Airworthiness and Environmental Protection (Regulation (EU) No 748/2012)*, Revision from November 2025 (1,041 pp.). https://www.easa.europa.eu/en/downloads/20143/en | `easa2025part21` | Point 21.A.41 Type-certificate (p. 143): the type certificate includes the type-certificate data sheet | `906169e6ac8371f8cd5412aa1fc19d945760431c3a5d1bb1d8f551a52b616552` |

Websites (no file): FAA Dynamic Regulatory System, https://drs.faa.gov (`faadrs`); EASA TCDS library,
https://www.easa.europa.eu/en/document-library/type-certificates (`easatcds`).

Not downloaded: the EUR-Lex text of Regulation (EU) No 748/2012 (EUR-Lex answers scripts with a challenge page); the
EASA Easy Access Rules above carry the same consolidated text.
